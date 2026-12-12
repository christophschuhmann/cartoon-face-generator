"""Adapt Robby's live room to the Roboteur Voice Lab speech WebSocket."""

import asyncio
import json
import os
import re
import secrets
import struct
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

from avatar_commands import explicit_actions

DEFAULT_BASE = "https://affect-fathers-watershed-dui.trycloudflare.com"
MAX_TAKE = 18 * 16000 * 2


def check_origin(request):
    origin = urlsplit(request.headers.get("Origin", ""))
    if origin.scheme not in ("http", "https") or origin.netloc != request.host:
        raise web.HTTPForbidden(text="Open the conversation from the Robby page.")


def memory_headers(key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid speaker workspace")
    return {"X-Robby-Memory-Key": key}


def public_snapshot(data, key):
    # A missing/stripped header would otherwise select the shared relay IP.
    if data.get("namespace") != "ns_" + key:
        raise ValueError("Unexpected speaker workspace")
    return {
        field: data[field] for field in ("speakers", "guests", "articles", "events")
    }


async def profiles(request):
    check_origin(request)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError
        key = body.get("key")
        headers = memory_headers(key)
        action = body.get("action")
        item = body.get("id", "")
        path = ""
        if action in ("speakers", "articles"):
            if not isinstance(item, str) or not re.fullmatch(
                r"[a-zA-Z0-9_-]{1,80}", item
            ):
                raise ValueError
            path = f"/{action}/{item}"
        elif action not in ("list", "clear"):
            raise ValueError
    except (ValueError, TypeError):
        raise web.HTTPBadRequest()
    url = os.getenv("ROBBY_ROBOTEUR_BASE_URL", DEFAULT_BASE).rstrip("/") + "/api/memory"
    try:
        async with ClientSession(
            timeout=ClientTimeout(total=12), headers=headers
        ) as http:
            async with http.get(url, allow_redirects=False) as response:
                response.raise_for_status()
                snapshot = public_snapshot(await response.json(), key)
            if action != "list":
                async with http.delete(url + path, allow_redirects=False) as response:
                    response.raise_for_status()
                    snapshot = public_snapshot((await response.json())["snapshot"], key)
            return web.json_response(snapshot, headers={"Cache-Control": "no-store"})
    except (TimeoutError, ClientError, KeyError, ValueError, TypeError):
        raise web.HTTPBadGateway(text="Voice Lab memory unavailable")


class VoiceLab:
    def __init__(self, browser, upstream, gated):
        self.browser = browser
        self.upstream = upstream
        self.gated = gated
        self.take_bytes = None
        self.turn = 0
        self.samples = self.played = 0
        self.done = False
        self.acknowledged = False
        self.history = []

    async def command(self, kind, **fields):
        await self.upstream.send_json({"type": kind, **fields})

    async def event(self, kind, **fields):
        await self.browser.send_json({"type": kind, **fields})

    async def acknowledge_playback(self):
        if self.done and not self.acknowledged and self.played >= self.samples:
            await self.command("playback_ended", turn=self.turn)
            self.acknowledged = True

    async def from_browser(self):
        async for message in self.browser:
            if message.type == WSMsgType.BINARY:
                data = message.data
                if self.gated:
                    if self.take_bytes is None or len(data) <= 8 or len(data) % 2:
                        continue
                    payload = data[
                        8:
                    ]  # existing local wakeword uploader prefixes two int32s
                    self.take_bytes += len(payload)
                    if self.take_bytes > MAX_TAKE:
                        self.take_bytes = None
                        await self.command("ptt_cancel")
                        await self.event(
                            "buddy_wake", state="waiting", reason="Recording discarded"
                        )
                        await self.event(
                            "notice",
                            text="Aufnahme zu lang. Bitte in höchstens 18 Sekunden erneut sprechen.",
                        )
                    else:
                        await self.upstream.send_bytes(payload)
                elif len(data) == 2048:
                    await self.upstream.send_bytes(
                        data
                    )  # 512 mic + 512 playback PCM16 samples
                continue
            if message.type != WSMsgType.TEXT:
                break
            cmd = message.data
            if cmd.startswith("text:"):
                text = cmd[5:].strip()
                if 0 < len(text) <= 1200:
                    await self.command("text", text=text)
            elif cmd == "interrupt" or cmd.startswith("interrupt:"):
                self.take_bytes = None
                await self.command("stop")
            elif cmd.startswith("played:"):
                parts = cmd.split(":")
                if (
                    len(parts) == 3
                    and parts[1] == str(self.turn)
                    and parts[2].isdecimal()
                ):
                    self.played = int(parts[2])
                    await self.acknowledge_playback()
            elif cmd.startswith("roboteur:voice:") and cmd[15:] in (
                "large17",
                "small_rl",
            ):
                await self.command("voice", voice=cmd[15:])
            elif self.gated and cmd == "buddy:browser:begin":
                self.take_bytes = 0
                await self.command("ptt_start")
            elif (
                self.gated
                and cmd in ("buddy:browser:go-de", "buddy:browser:go")
                and self.take_bytes is not None
            ):
                self.take_bytes = None
                await self.command("ptt_end")
                await self.event(
                    "buddy_wake", state="waiting", reason="Request submitted"
                )
            elif self.gated and cmd in ("buddy:browser:cancel", "buddy:browser:stop"):
                self.take_bytes = None
                await self.command("ptt_cancel")

    async def from_upstream(self):
        async for message in self.upstream:
            if message.type == WSMsgType.BINARY:
                data = message.data
                if (
                    len(data) > 4
                    and len(data) % 2 == 0
                    and struct.unpack_from("<I", data)[0] == self.turn
                ):
                    self.samples += (len(data) - 4) // 2
                    await self.browser.send_bytes(data)
                continue
            if message.type != WSMsgType.TEXT:
                break
            m = json.loads(message.data)
            kind = m.get("type")
            if kind == "interrupt":
                self.turn = m["turn"]
                self.samples = self.played = 0
                self.done = self.acknowledged = False
                await self.event("barge")
            elif m.get("turn", self.turn) != self.turn:
                continue
            elif kind == "speaker_identity":
                await self.event(
                    "speaker_identity",
                    **{
                        k: m.get(k)
                        for k in (
                            "status",
                            "cluster_id",
                            "speaker_id",
                            "display_name",
                            "epistemic_tier",
                            "name_hint",
                            "collision_with",
                        )
                    },
                )
            elif kind == "memory_state":
                # Never relay the namespace, embeddings, notes or enrollment log over the audio connection.
                await self.event(
                    "speaker_profiles",
                    profiles=[
                        {
                            "id": s["speaker_id"],
                            "name": s["display_name"],
                            "tier": s["epistemic_tier"],
                        }
                        for s in m.get("speakers", [])
                    ],
                )
            elif kind == "speech_check":
                await self.event(
                    "speech_check",
                    accepted=m.get("accepted"),
                    reason=m.get("reason"),
                    command=m.get("command"),
                )
            elif kind == "transcript":
                text = m.get("text", "")
                await self.event("roboteur_turn", reply_id=self.turn)
                if m.get("input") != "text":
                    await self.event("user_turn", text=text)
                steps = explicit_actions(text, history=self.history)
                self.history = (self.history + [{"role": "user", "content": text}])[-8:]
                if steps:
                    await self.event("action", id=f"roboteur-{self.turn}", steps=steps)
            elif kind == "delta":
                await self.event("transcript", role="robby", text=m.get("text", ""))
            elif kind == "sources":
                await self.event(
                    "lookup",
                    sources=[
                        {"title": s.get("label", ""), "url": s.get("url", "")}
                        for s in m.get("sources", [])
                        if isinstance(s, dict)
                    ],
                )
            elif kind in ("done", "idle"):
                self.done = True
                await self.event("turn_done", timing=m.get("timing", {}))
                await self.acknowledge_playback()
            elif kind == "voice":
                await self.event(
                    "roboteur_voice",
                    voice=m.get("voice"),
                    unavailable=bool(m.get("unavailable")),
                )
            elif kind == "error":
                await self.event("barge")
                await self.event(
                    "error",
                    error=m.get("message")
                    or "Der Voice-Lab-Endpunkt meldet einen Fehler.",
                )
        if not self.browser.closed:
            await self.event(
                "error",
                error="Voice-Lab-Verbindung beendet. Bitte Gespräch neu starten.",
            )


async def socket(request):
    check_origin(request)
    browser = web.WebSocketResponse(heartbeat=25, max_msg_size=65536)
    await browser.prepare(request)
    base = os.getenv("ROBBY_ROBOTEUR_BASE_URL", DEFAULT_BASE).rstrip("/")
    try:
        # Legacy clients have no device key. Isolate each of their connections.
        key = secrets.token_hex(32)
        mobile = request.query.get("profiles") == "1"
        if mobile:
            init = await asyncio.wait_for(browser.receive_json(), 8)
            if not isinstance(init, dict) or init.get("type") != "roboteur_init":
                raise ValueError("Missing profile handshake")
            key = init.get("key")
        async with ClientSession(
            headers=memory_headers(key),
            timeout=ClientTimeout(total=None, sock_connect=8),
        ) as http:
            async with asyncio.timeout(12):
                async with http.get(base + "/health") as response:
                    response.raise_for_status()
                    health = await response.json()
                    if not health.get("ready"):
                        raise RuntimeError("not ready")
                upstream = await http.ws_connect(
                    base + "/ws", heartbeat=30, max_msg_size=2**20
                )
            async with upstream:
                lab = VoiceLab(browser, upstream, request.query.get("mode") == "buddy")
                first = await asyncio.wait_for(upstream.receive_json(), 8)
                if first.get("type") != "ready" or first.get("sample_rate") not in (
                    24000,
                    48000,
                ):
                    raise RuntimeError("Voice Lab unavailable")
                if not lab.gated and not first.get("playback_reference"):
                    raise RuntimeError("missing playback reference support")
                if mobile:
                    state = await asyncio.wait_for(upstream.receive_json(), 5)
                    public_snapshot(state, key)
                await lab.command("language", language="de")
                await lab.command(
                    "mode",
                    mode="ptt" if lab.gated else "open",
                    playback_reference=not lab.gated,
                )
                await lab.event(
                    "live_ready",
                    sample_rate=first["sample_rate"],
                    voice=first.get("voice"),
                    voices=first.get("voices", []),
                    active_speaker_barge_in=bool(health.get("active_speaker_barge_in")),
                    speaker_memory=bool(health.get("speaker_memory")),
                )
                jobs = [
                    asyncio.create_task(lab.from_browser()),
                    asyncio.create_task(lab.from_upstream()),
                ]
                try:
                    finished, _ = await asyncio.wait(
                        jobs, return_when=asyncio.FIRST_COMPLETED
                    )
                    for job in finished:
                        job.result()
                finally:
                    for job in jobs:
                        job.cancel()
                    await asyncio.gather(*jobs, return_exceptions=True)
                    if not upstream.closed:
                        await lab.command("session_close")
    except (
        TimeoutError,
        ClientError,
        ConnectionError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        if not browser.closed:
            await browser.send_json(
                {
                    "type": "error",
                    "error": "Voice Lab ist nicht erreichbar oder ausgelastet. Bitte erneut starten.",
                }
            )
    finally:
        await browser.close()
    return browser
