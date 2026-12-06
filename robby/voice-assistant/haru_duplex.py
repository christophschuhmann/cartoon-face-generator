"""Microphone-clocked Haru speech and captions. No ASR, text planner or speech synthesizer."""

import asyncio
from collections import deque
import struct
import time

from aiohttp import WSMsgType
import numpy as np
import soxr

from haru_echo import PlaybackReference
from pause_vad import SpeechClock


class ConversationModel:
    """Apply a vocabulary mask only to the native session; share all resident weights."""

    def __init__(self, model):
        import torch

        self.base = model
        # The GGUF output head also has padded and audio-control rows beyond
        # the text tokenizer. Only genuine text plus the two timing IDs belong
        # on the audible conversation lane.
        text_rows = model.tokenizer.get_vocab_size(with_added_tokens=True)
        reserved = set(range(text_rows, model.output_embedding.shape[0]))
        reserved.update(model.tokenizer.get_added_tokens_decoder())
        reserved -= {model.config.pad_token_id, model.config.eop_token_id}
        self.controls = torch.tensor(
            sorted(reserved), device=model.device, dtype=torch.long
        )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, *args):
        return self.base(*args)

    def logits(self, hidden):
        return self.base.logits(hidden).index_fill_(-1, self.controls, float("-inf"))


class DuplexRoom:
    def __init__(self, ws, voice, gpu):
        self.ws, self.voice, self.gpu = ws, voice, gpu
        self.input = bytearray()
        self.resampler = soxr.ResampleStream(16000, 24000, 1, quality="LQ")
        self.wake = asyncio.Event()
        self.echo = PlaybackReference()
        self.human = SpeechClock()
        self.robot = SpeechClock()
        self.time = 0.0
        self.human_end = self.robot_end = -100.0
        self.human_frames = 0
        self.armed = self.speaking = self.hold = False
        self.interrupted = False
        self.lead = deque(maxlen=2)
        self.reply_id = 1
        self.generation = 0
        self.dropped = 0

    async def close_floor(self, cut=False):
        self.generation += 1
        self.armed = self.speaking = self.hold = False
        self.lead.clear()
        self.reply_id += 1
        await self.ws.send_json({"type": "barge" if cut else "turn_done"})

    async def receive(self):
        started = time.monotonic()
        received = 0
        async for message in self.ws:
            if message.type == WSMsgType.BINARY:
                if not 8 < len(message.data) <= 32008 or len(message.data) % 2:
                    raise ValueError("Invalid microphone packet")
                raw = message.data[8:]
                received += len(raw)
                if received > 32000 * (time.monotonic() - started + 3) * 1.15:
                    raise ValueError("Input rate exceeded")
                reply, offset = struct.unpack_from("<ii", message.data)
                raw = self.echo.clean(raw, reply, offset)
                x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
                self.input.extend(
                    self.resampler.resample_chunk(x).astype("<f4").tobytes()
                )
                if len(self.input) > 8 * 12800:
                    discard = (len(self.input) // 12800 - 3) * 12800
                    del self.input[:discard]
                    self.dropped += discard // 12800
                self.wake.set()
            elif message.type == WSMsgType.TEXT:
                if message.data == "interrupt":
                    self.interrupted = True
                    await self.close_floor(cut=True)
                elif message.data.startswith("text:"):
                    await self.ws.send_json(
                        {
                            "type": "notice",
                            "text": "Haru-Duplex verwendet das Mikrofon.",
                        }
                    )
            else:
                break

    async def emit(self, frame, ticket):
        if ticket != self.generation:
            return
        samples = np.rint(frame.audio.clip(-1, 1) * 32767).astype("<i2")
        self.echo.add(self.reply_id, samples)
        await self.ws.send_bytes(struct.pack("<i", self.reply_id) + samples.tobytes())
        if ticket == self.generation and frame.text:
            await self.ws.send_json(
                {"type": "transcript", "role": "robby", "text": frame.text}
            )

    async def advance(self, x):
        self.time += 3200 / 24000
        before = self.human.last_speech
        self.human.feed(soxr.resample(x, 24000, 16000, quality="LQ"), self.time)
        human = self.human.last_speech > before
        self.human_frames = self.human_frames + 1 if human else 0
        prior_end = self.human_end
        if human:
            self.human_end = self.time
        if self.interrupted and not human:
            self.interrupted = False
        if human and not self.armed and not self.interrupted:
            self.armed = True
            self.robot_end = self.time
        if self.speaking and human and prior_end + 0.32 < self.time:
            self.hold = True
        if self.speaking and self.hold and self.human_frames >= 2:
            await self.close_floor(cut=True)
            self.armed = self.hold = True
        if self.hold and self.time - self.human_end >= 0.20:
            self.hold = False
        # While the gate is closed, commit the actual microphone and silence on
        # the robot lane. Muting the socket alone would leave it talking to itself
        # in the KV cache. During ordinary listening/speaking, step is upstream.
        if not self.armed or self.hold:
            await self.gpu(self.voice.listen, x)
            return
        ticket = self.generation
        frame = await self.gpu(self.voice.step, x)
        if ticket != self.generation:
            return
        before = self.robot.last_speech
        self.robot.feed(
            soxr.resample(frame.audio, 24000, 16000, quality="LQ"), self.time
        )
        audible = self.robot.last_speech > before
        if audible or frame.text.strip():
            self.robot_end = self.time
            if not self.speaking:
                self.speaking = True
                await self.ws.send_json(
                    {"type": "haru_voice", "voice": "Mira", "engine": "Haru direkt"}
                )
                for previous in tuple(self.lead):
                    await self.emit(previous, ticket)
                self.lead.clear()
        if ticket != self.generation:
            return
        if self.speaking:
            await self.emit(frame, ticket)
        else:
            self.lead.append(frame)
        if ticket != self.generation:
            return
        quiet = self.time - self.human_end
        if (
            quiet >= 12
            or (self.speaking and quiet >= 0.8 and self.time - self.robot_end >= 0.8)
            or (not self.speaking and quiet >= 4)
        ):
            await self.close_floor()

    async def clock(self):
        while True:
            if len(self.input) < 12800:
                self.wake.clear()
                await self.wake.wait()
                continue
            x = np.frombuffer(self.input[:12800], "<f4")
            del self.input[:12800]
            if self.voice.session._cache.length >= 3850:
                await self.close_floor(cut=self.speaking)
                await self.gpu(self.voice.start_native)
                await self.ws.send_json(
                    {
                        "type": "notice",
                        "text": "Harus akustisches Kontextfenster beginnt neu.",
                    }
                )
            if self.dropped:
                await self.ws.send_json(
                    {
                        "type": "notice",
                        "text": f"Haru war ausgelastet. {self.dropped * 2 / 15:.1f} Sekunden Mikrofonton übersprungen.",
                    }
                )
                self.dropped = 0
            await self.advance(x)

    async def run(self):
        await self.ws.send_json(
            {
                "type": "live_ready",
                "mode": "open",
                "model": "haru",
                "path": "native_duplex",
            }
        )
        tasks = [asyncio.create_task(fn()) for fn in (self.clock, self.receive)]
        try:
            done, _ = await asyncio.wait(
                tasks, timeout=420, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                await self.ws.send_json(
                    {
                        "type": "error",
                        "text": "Sieben Minuten erreicht. Du kannst ein neues Gespräch starten.",
                    }
                )
            for t in done:
                t.result()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
