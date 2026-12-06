"""Same-origin access to the one-session, loopback-only Haru worker."""

import asyncio
from urllib.parse import urlsplit
import aiohttp
from aiohttp import web


async def socket(request):
    origin = urlsplit(request.headers.get("Origin", ""))
    if origin.scheme not in ("http", "https") or origin.netloc != request.host:
        raise web.HTTPForbidden(text="Open the microphone from Robby.")
    mode = request.query.get("mode")
    if mode not in ("buddy", "open"):
        raise web.HTTPBadRequest(text="Choose a microphone mode.")
    browser = web.WebSocketResponse(max_msg_size=33000, heartbeat=30)
    await browser.prepare(request)

    async def forward(src, dst):
        async for message in src:
            if message.type == aiohttp.WSMsgType.TEXT:
                await dst.send_str(message.data)
            elif message.type == aiohttp.WSMsgType.BINARY:
                await dst.send_bytes(message.data)
            else:
                break

    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=3)
        ) as http:
            async with http.ws_connect(
                "http://127.0.0.1:8837/ws", params={"mode": mode, "memory": request.query.get("memory","0")}, heartbeat=30
            ) as upstream:
                tasks = [
                    asyncio.create_task(forward(src, dst))
                    for src, dst in [(browser, upstream), (upstream, browser)]
                ]
                try:
                    done, _ = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in done:
                        t.result()
                finally:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
    except (OSError, aiohttp.ClientError, TimeoutError) as err:
        if not browser.closed:
            busy = isinstance(err, aiohttp.WSServerHandshakeError) and err.status == 429
            await browser.send_json(
                {
                    "type": "error",
                    "text": "Haru führt gerade ein anderes Gespräch."
                    if busy
                    else "Der lokale Haru-Server ist gerade nicht verfügbar.",
                }
            )
    finally:
        await browser.close()
    return browser
