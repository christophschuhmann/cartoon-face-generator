"""Regression cases for silence, interruption and control-token masking on the native lane."""

from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from haru_duplex import ConversationModel, DuplexRoom


class LevelDetector:
    def __init__(self):
        self.last_speech = -100.0

    def feed(self, x, end):
        if float(np.max(np.abs(x))) > 0.01:
            self.last_speech = end


class DuplexTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.silence = np.zeros(3200, np.float32)
        self.speech = np.full(3200, 0.08, np.float32)
        self.voice = Mock()
        self.frame = SimpleNamespace(audio=self.speech.copy(), text="Hallo")
        self.voice.step.return_value = self.frame
        self.ws = AsyncMock()

        async def gpu(fn, *args):
            return fn(*args)

        with patch("haru_duplex.SpeechClock", LevelDetector):
            self.room = DuplexRoom(self.ws, self.voice, gpu)

    async def test_silence_never_opens_floor_and_input_stays_live(self):
        for _ in range(32):
            await self.room.advance(self.silence)
        self.assertEqual(self.voice.listen.call_count, 32)
        self.voice.step.assert_not_called()
        self.ws.send_bytes.assert_not_awaited()

    async def test_new_human_speech_cuts_once_then_remains_in_context(self):
        await self.room.advance(self.speech)
        for _ in range(4):
            await self.room.advance(self.silence)
        for _ in range(5):
            await self.room.advance(self.speech)
        self.assertEqual(
            sum(
                call.args[0]["type"] == "barge"
                for call in self.ws.send_json.await_args_list
            ),
            1,
        )
        self.assertGreaterEqual(self.voice.listen.call_count, 4)
        await self.room.advance(self.silence)
        await self.room.advance(self.silence)
        self.assertTrue(self.room.speaking)

    async def test_manual_stop_during_inference_drops_old_pcm_and_caption(self):
        async def stop_while_busy(fn, x):
            await self.room.close_floor(cut=True)
            return self.frame

        self.room.gpu = stop_while_busy
        await self.room.advance(self.speech)
        self.ws.send_bytes.assert_not_awaited()
        self.assertEqual(
            [x.args[0]["type"] for x in self.ws.send_json.await_args_list], ["barge"]
        )

    def test_only_real_words_and_duplex_timing_ids_are_sampleable(self):
        import torch

        base = Mock(
            device="cpu",
            config=SimpleNamespace(pad_token_id=8, eop_token_id=7),
            output_embedding=torch.zeros(11, 2),
        )
        base.tokenizer.get_vocab_size.return_value = 6
        base.tokenizer.get_added_tokens_decoder.return_value = {
            3: "<think>",
            4: "</think>",
            5: "<|im_start|>",
        }
        base.logits.return_value = torch.ones(1, 11)
        logits = ConversationModel(base).logits(None)[0]
        self.assertEqual(
            torch.where(torch.isfinite(logits))[0].tolist(), [0, 1, 2, 7, 8]
        )
