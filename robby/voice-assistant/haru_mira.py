"""Own the reference-conditioned readout worker for the lifetime of the Haru service."""

import asyncio
import os
from pathlib import Path
import tempfile
import time

import httpx
import numpy as np
from haru_reference import MIRA_SHA


class MiraReader:
    def __init__(self):
        self.directory = tempfile.TemporaryDirectory(prefix="robby-mira-")
        self.socket = Path(self.directory.name) / "readout.sock"
        self.http = httpx.AsyncClient(
            base_url="http://local",
            timeout=65,
            transport=httpx.AsyncHTTPTransport(uds=str(self.socket)),
        )
        self.lock = asyncio.Lock()
        self.process = None
        self.ready = False

    async def start(self):
        async with self.lock:
            if (
                self.process is not None
                and self.process.returncode is None
                and self.ready
            ):
                return
            self.ready = False
            if self.process is None or self.process.returncode is not None:
                self.socket.unlink(missing_ok=True)
                self.process = await asyncio.create_subprocess_exec(
                    str(Path(__file__).with_name("start_haru_mira.sh")),
                    env={**os.environ, "ROBBY_MIRA_SOCKET": str(self.socket)},
                )
            deadline = time.monotonic() + 120
            while self.process.returncode is None and time.monotonic() < deadline:
                if self.socket.exists():
                    try:
                        response = await self.http.get("/health", timeout=2.0)
                        if (
                            response.is_success
                            and response.json().get("reference_sha256") == MIRA_SHA
                        ):
                            self.ready = True
                            return
                    except httpx.TransportError:
                        pass
                await asyncio.sleep(0.25)
            raise RuntimeError("Humaneness Mira worker failed readiness")

    async def render(self, text, language, seed):
        await self.start()
        response = await self.http.post(
            "/render", json=dict(text=text, language=language, seed=seed)
        )
        response.raise_for_status()
        if (
            response.headers.get("X-Reference-SHA256") != MIRA_SHA
            or not response.content
            or len(response.content) % 2
        ):
            raise ValueError("Invalid Mira readout")
        return np.frombuffer(response.content, "<i2")

    async def close(self):
        if self.process and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 8)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()
        await self.http.aclose()
        self.directory.cleanup()
