"""Private, single-GPU readout for Haru, using the original Humaneness Small Mira reference."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import sys

from aiohttp import web
import numpy as np
import soxr

from haru_reference import MIRA_SHA, SMALL_ROOT, mira_reference


class Renderer:
    def __init__(self):
        # The Small runtime and Haru have independent Transformers and CUDA environments.
        sys.path.insert(0, str(SMALL_ROOT))
        from acting_engine import ActingEngine
        from prompting import build

        self.reference = str(mira_reference())
        self.engine = ActingEngine("small_rl")
        self.build = build
        self.engine.reference(self.reference)

    def render(self, text, language, seed):
        direction = (
            "Warm, relaxed conversation in a clear, natural voice. "
            "Follow the reference speaker's timbre and cadence. Say the supplied words once."
        )
        spec = self.build(
            {"text": text, "general": direction},
            "caption",
            language,
            reference_identity=True,
        )
        (wave,) = self.engine.generate_many(
            [spec],
            guidance=1.5,
            seed=seed,
            reference_path=self.reference,
            temperature=0.8,
            streaming=False,
            batch_size=1,
        )
        pcm = soxr.resample(np.asarray(wave, dtype=np.float32), self.engine.sr, 24000)
        if not pcm.size or not np.isfinite(pcm).all():
            raise ValueError("Empty or invalid Humaneness waveform")
        return np.rint(pcm.clip(-1, 1) * 32767).astype("<i2").tobytes()


async def setup(app):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mira-gpu")
    try:
        renderer = await asyncio.get_running_loop().run_in_executor(pool, Renderer)
        app["renderer"] = renderer
        app["pool"] = pool
        app["slot"] = asyncio.Lock()
        yield
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


async def render(request):
    body = await request.json()
    text, lang, seed = body["text"], body["language"], body["seed"]
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > 1600
        or len(text.split()) > 120
        or lang not in ("de", "en")
        or type(seed) is not int
    ):
        raise web.HTTPBadRequest(text="Invalid readout request")
    async with request.app["slot"]:
        pcm = await asyncio.get_running_loop().run_in_executor(
            request.app["pool"], request.app["renderer"].render, text, lang, seed
        )
    return web.Response(
        body=pcm,
        content_type="application/octet-stream",
        headers={"X-Reference-SHA256": MIRA_SHA},
    )


async def health(request):
    return web.json_response(
        {"voice": "Mira", "reference_sha256": MIRA_SHA, "model": "small_rl"}
    )


if __name__ == "__main__":
    app = web.Application(client_max_size=16_384)
    app.cleanup_ctx.append(setup)
    app.router.add_get("/health", health)
    app.router.add_post("/render", render)
    web.run_app(app, path=os.environ["ROBBY_MIRA_SOCKET"], access_log=None)
