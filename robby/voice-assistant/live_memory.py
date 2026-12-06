"""Private live-session memory shared by Gemini, Haru and the classic wiki."""
import asyncio
import json
from urllib.parse import urlsplit

from aiohttp import web
from knowledge_memory import MemoryStore, bounded_history, compact, retrieve, settings
from memory_session import MemorySession


async def existing(capability, root=None):
    try:
        return await asyncio.to_thread(MemoryStore, capability, root, create=False)
    except FileNotFoundError:
        return None


async def controls(request):
    origin = urlsplit(request.headers.get("Origin", ""))
    if origin.scheme not in ("http", "https") or origin.netloc != request.host:
        raise web.HTTPForbidden()
    if request.content_type != "application/json" or request.content_length is None or request.content_length > 4096:
        raise web.HTTPBadRequest(text="Invalid request")
    data = await request.json()
    try:
        key, action = data["capability"], data["action"]
        store = await existing(key)
        result = {}
        if action in ("reset", "clear_history", "invalidate", "delete"):
            # Publish the epoch even for an empty workspace: a session may
            # already hold epoch zero while its first exchange is in flight.
            store = store or await asyncio.to_thread(MemoryStore, key)
            if action == "delete":
                await asyncio.to_thread(store.delete, data.get("id"))
            else:
                await asyncio.to_thread(getattr(store, action))
        state, rows = await asyncio.to_thread(store.snapshot) if store else ({"history":[]}, {})
        if action in ("list", "search"):
            entries = sorted(rows.values(), key=lambda row: row["title"].casefold())
            if action == "search":
                entries, _ = retrieve(rows, str(data.get("query", ""))[:500], 10000, 0)
            result["entries"] = [{k: row[k] for k in ("id","kind","title","summary")} for row in entries]
        elif action == "entry":
            result["entry"] = rows.get(data.get("id"))
        elif action not in ("status", "clear_history", "reset", "invalidate", "delete"):
            raise ValueError()
        result.update(count=len(rows), messages=len(state["history"]))
        return web.json_response(result, headers={"Cache-Control":"no-store"})
    except (ValueError, KeyError, TypeError):
        raise web.HTTPBadRequest(text="Could not access this memory workspace")


class LiveMemory:
    def __init__(self, send, root=None):
        self.session = MemorySession(send, root)
        self.key = None

    async def handshake(self, ws):
        data = await ws.receive_json(timeout=8)
        if not isinstance(data, dict) or data.get("type") != "memory_init":
            raise ValueError("Missing memory settings")
        return await self.open(data)

    async def open(self, data):
        s = self.session
        s.config = settings(data)
        if not s.config["enabled"]:
            return ""
        key = data.get("capability")
        s.store = await existing(key, s.root)
        self.key = key
        if not s.store:
            return ""
        state, _ = await asyncio.to_thread(s.store.snapshot)
        s.epoch = state["epoch"]
        # A small prefix leaves space for native audio; never replay an old
        # question as a user message that the model should answer again.
        recent, _ = bounded_history(state["history"], min(s.config["history_budget"], 1000))
        return compact(recent) if recent else ""

    async def lookup(self, query):
        s = self.session
        if not self.key or not s.store or not s.config["knowledge_budget"]:
            return []
        state, rows = await asyncio.to_thread(s.store.snapshot)
        if state["epoch"] != s.epoch:
            return []
        return await asyncio.to_thread(self.recall,rows,query[:500])

    def recall(self, rows, query):
        s = self.session
        hits, _ = retrieve(rows, query, s.config["knowledge_budget"], s.config["hops"])
        return [{k:r[k] for k in ("title","summary","detail") if k in r} for r in hits]

    async def complete(self, user, reply):
        if not self.key or not user.strip():
            return
        s = self.session
        try:
            if not s.store:
                s.store = await asyncio.to_thread(MemoryStore, self.key, s.root)
            rows = [{"role":"user","content":user.strip()[:2000]}]
            if reply.strip():
                rows.append({"role":"assistant","content":reply.strip()[:2500]})
            history = await asyncio.to_thread(s.store.append_exchange, rows, s.config["history_budget"], s.epoch)
            if history is not None:
                s.enqueue({"llm_selection":{"model":"gemma26","provider":"local"},"history_saved":True}, history)
        except (OSError, ValueError):
            await s.notice(state="error",error="Memory unavailable")
