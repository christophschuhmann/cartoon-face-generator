"""Loopback-only local Haru service. Robby's public web process owns the origin check."""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from aiohttp import web
import numpy as np
from haru_engine import HaruVoice
from haru_mira import MiraReader

pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haru-gpu")
voice = None
occupied = False
log = logging.getLogger("haru.live")


async def gpu(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(pool, fn, *args)


async def startup(app):
    global voice
    started = time.monotonic()
    voice = await gpu(HaruVoice)
    await gpu(voice.start_native)
    times = []
    for _ in range(12):
        f = await gpu(voice.step, np.zeros(3200, np.float32))
        times.append(f.seconds)
    log.info(
        "Ready with Mira reference, %.1f s startup, %.1f ms per warm frame",
        time.monotonic() - started,
        np.median(times[-8:]) * 1000,
    )


async def start_mira(app):
    app["mira"] = MiraReader()
    # Verified readout starts its worker lazily. Native duplex never requests it.


async def close_mira(app):
    await app["mira"].close()


async def socket(request):
    global occupied
    from haru_room import Room

    if occupied:
        raise web.HTTPTooManyRequests(text="Haru ist gerade in einem anderen Gespräch.")
    mode = request.query.get("mode")
    if mode not in ("open", "buddy"):
        raise web.HTTPBadRequest(text="Invalid microphone mode")
    occupied = True
    ws = web.WebSocketResponse(max_msg_size=33000, heartbeat=30)
    try:
        await ws.prepare(request)
        room = Room(ws, mode, voice, gpu, request.app["mira"])
        config = None
        if request.query.get("memory") == "1":
            config = await ws.receive_json(timeout=8)
            if not isinstance(config, dict) or config.get("type") != "memory_init":
                raise ValueError("Missing session preferences")
        if config and config.get("haru_audio") == "duplex":
            from haru_duplex import DuplexRoom

            if mode != "open":
                raise ValueError("Native duplex requires streaming microphone audio")
            await gpu(voice.start_native)
            await DuplexRoom(ws, voice, gpu).run()
        else:
            recent = await room.memory.open(config) if config else ""
            await gpu(voice.start, recent)
            await room.run()
    except Exception as exc:
        log.error("Conversation closed (%s)", type(exc).__name__, exc_info=True)
        if not ws.closed:
            await ws.send_json(
                {"type": "error", "text": "Haru-Sitzung beendet. Bitte neu starten."}
            )
    finally:
        await ws.close()
        occupied = False
    return ws


async def health(request):
    return web.json_response(
        {
            "model": "Haru-122B-A10B-Preview",
            "voice": "Mira",
            "mira_readout_ready": request.app["mira"].ready
            and request.app["mira"].process.returncode is None,
            "ready": voice is not None,
            "busy": occupied,
        }
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = web.Application()
    app.router.add_get("/ws", socket)
    app.router.add_get("/health", health)
    app.on_startup.append(startup)
    app.on_startup.append(start_mira)
    app.on_cleanup.append(close_mira)
    web.run_app(app, host="127.0.0.1", port=8837, access_log=None)
