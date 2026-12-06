"""Turn ownership at boundaries where ASR or a lookup can finish late."""

import asyncio
import unittest

import numpy as np
from unittest.mock import AsyncMock, Mock, patch

from haru_room import Room
from haru_readout import matches, voice_explanation
from haru_hearing import agree, check_microphone, conversation_words, resolve


class TurnTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.socket = AsyncMock()
        self.voice = Mock()
        self.gpu = AsyncMock()
        self.room = Room(self.socket, "buddy", self.voice, self.gpu)
        self.room.plan = AsyncMock(return_value="Eine passende Antwort.")

        async def open_floor(question, script, epoch):
            self.room.muted = False

        self.room.play_reply = AsyncMock(side_effect=open_floor)

    async def test_minute_long_buddy_recording_keeps_every_sample(self):
        r = self.room
        received = []

        async def transcribe(url, content, timeout):
            received.append(len(content) // 4)
            response = Mock()
            response.json.return_value = {"text": "Teil " + str(len(received))}
            return response

        r.http = Mock()
        r.http.post = transcribe
        transcript = await r.asr(b"xx" * (60 * 16000))
        self.assertEqual(sum(received), 60 * 16000)
        self.assertLessEqual(max(received), 26 * 16000)
        self.assertEqual(transcript, "Teil 1 Teil 2 Teil 3")

    async def test_one_request_can_open_the_output_lane_only_once(self):
        r = self.room
        self.assertTrue(r.muted)
        await r.command("text", "Wie geht es dir?", r.epoch)
        self.assertFalse(r.muted)
        r.in_reply = True
        r.output_text = "Gut, und dir?"
        r.memory.complete = AsyncMock()
        await r.finish_turn()
        self.assertTrue(r.muted)
        self.assertFalse(r.in_reply)
        r.memory.complete.assert_awaited_once_with("Wie geht es dir?", "Gut, und dir?")
        r.asr = AsyncMock(return_value="")
        await r.command("audio", b"", r.epoch)
        self.assertTrue(r.muted)
        r.asr = AsyncMock(side_effect=TimeoutError())
        await r.command("audio", b"", r.epoch)
        self.assertTrue(r.muted)
        await r.command("text", "Eine neue Frage.", r.epoch)
        self.assertFalse(r.muted)

    async def test_wake_controls_without_a_request_never_open_the_floor(self):
        r = self.room
        await r.command("text", "Hey Buddy, Go Buddy", r.epoch)
        self.assertTrue(r.muted)
        self.gpu.assert_not_awaited()

    async def test_old_asr_cannot_unmute_after_stop(self):
        started = asyncio.Event()

        async def slow_asr(raw):
            started.set()
            await asyncio.Event().wait()

        r = self.room
        r.asr = slow_asr
        r.submit("audio", b"xx")
        old = r.pending
        await started.wait()
        r.supersede()
        await r.yield_floor()
        await asyncio.gather(old, return_exceptions=True)
        self.assertTrue(r.muted)
        self.gpu.assert_not_awaited()

    async def test_correction_abandons_lookup(self):
        r = self.room
        started = asyncio.Event()

        async def slow_lookup(name, text):
            started.set()
            await asyncio.Event().wait()

        r.lookup = slow_lookup
        r.submit("text", "Wie wird das Wetter in Berlin?")
        old = r.pending
        await asyncio.wait_for(started.wait(), 2)
        r.supersede()
        await r.yield_floor()
        r.submit("text", "Wie viel ist zwei plus zwei?")
        await asyncio.gather(old, return_exceptions=True)
        await r.pending
        self.assertFalse(r.muted)
        r.play_reply.assert_awaited_once_with(
            "Wie viel ist zwei plus zwei?", "Eine passende Antwort.", r.epoch
        )
        self.assertFalse(any(c.args[2] == "system" for c in self.gpu.await_args_list))

    async def test_stop_with_name_and_substantive_followup(self):
        r = self.room
        for text in ("Stopp, Robby!", "Hey Robby, hör bitte auf."):
            await r.command("text", text, r.epoch)
            self.assertTrue(r.muted)
        self.gpu.assert_not_awaited()
        text = "Stopp, Robby, ich meinte Paris."
        await r.command("text", text, r.epoch)
        r.play_reply.assert_awaited_once_with(text, "Eine passende Antwort.", r.epoch)
        self.assertFalse(r.muted)

    def test_acoustic_readback_requires_the_answer_in_order(self):
        self.assertTrue(matches("Eins, zwei, drei, vier, fünf.", "1, 2, 3, 4, 5!"))
        self.assertFalse(matches("Eins zwei drei vier fünf.", "Eins, zwei."))
        self.assertFalse(matches("Das ist nicht richtig.", "Das ist richtig."))
        self.assertFalse(
            matches("Die Hauptstadt ist Paris.", "Die Hauptstadt ist Berlin.")
        )
        self.assertFalse(matches("Ja.", "Ja. Was gibt es heute?"))
        self.assertFalse(matches("-7 Grad.", "Sieben Grad."))
        self.assertFalse(matches("Code 05.", "Code fünf."))

    def test_microphone_disagreement_checks_numbers_and_negation(self):
        self.assertTrue(
            agree("Bitte zähle von eins bis fünf.", "Bitte zähle von 1 bis 5")
        )
        self.assertFalse(
            agree("Ich möchte das nicht machen.", "Ich möchte das machen.")
        )
        self.assertFalse(agree("Bitte zähle bis 6.", "Bitte zähle bis fünf."))
        with patch(
            "haru_hearing.decode",
            side_effect=[
                ("unverständliche Worte", False, "de", 0.7),
                ("etwas anderes", False, "de", 0.6),
            ],
        ):
            self.assertEqual(resolve(bytes(32000), "noch etwas"), ("noch etwas", True))

    def test_addressed_greeting_does_not_name_the_human(self):
        self.assertEqual(
            conversation_words("Alex, wie geht es dir?"), "wie geht es dir?"
        )
        self.assertEqual(
            conversation_words("Hello Robby, how are you today?"), "how are you today?"
        )
        for text in (
            "Ich bin Alex, wie geht es dir?",
            "Wie geht es Alex?",
            "Hallo! Ich heiße Juri.",
        ):
            self.assertEqual(conversation_words(text), text)

    async def test_standalone_stop_bypasses_auxiliary_recognition(self):
        with patch("haru_hearing.resolve", side_effect=AssertionError):
            self.assertEqual(
                await check_microphone(bytes(32000), "Stop, Robby!"),
                ("Stop, Robby!", False),
            )

    async def test_close_continuation_retains_first_clause_once(self):
        r = self.room
        r.mode = "open"

        class Vad:
            last_speech = -1.0

            def feed(self, samples, end):
                if samples.any():
                    self.last_speech = end

        r.vad = Vad()
        r.submit = Mock()

        async def feed(bits, count, playback=False):
            for _ in range(count):
                await r.transcribe_segment(bits * 320, playback)

        await feed(b"aa", 15)
        await feed(b"\0\0", 37)
        first = r.submit.call_args.args[1]
        key = r.segment_id
        await feed(b"bb", 15)
        await feed(b"\0\0", 37)
        second = r.submit.call_args.args[1]
        self.assertEqual(r.segment_id, key)
        self.assertTrue(second.startswith(first))
        self.assertEqual(second.count(b"aa"), 15 * 320)
        self.assertEqual(second.count(b"bb"), 15 * 320)
        await feed(b"cc", 15, playback=True)
        await feed(b"\0\0", 37)
        self.assertNotEqual(r.segment_id, key)
        self.assertNotIn(b"bb", r.submit.call_args.args[1])

    def test_voice_diagnostic_uses_actual_engine_only_for_direct_questions(self):
        question = "Aber warum redest du jetzt einfach mal mit der lokalen Stimme?"
        self.assertIn(
            "Vorlesemodell", voice_explanation(question, "Humaneness Small 1.1")
        )
        self.assertIn("direkt gesprochen", voice_explanation(question, "Haru"))
        self.assertNotIn("letzten Satz", voice_explanation(question, None))
        self.assertIsNone(voice_explanation("Wer ist Thorsten?", "Haru"))
        self.assertIsNone(
            voice_explanation(
                "Sprich mit anderer Stimme und erzähle eine Geschichte.", None
            )
        )
        self.assertIn("Mira", voice_explanation("Which voice are you using now?", None))

    async def test_fallback_retries_same_reference_and_announces_after_verification(
        self,
    ):
        r = self.room
        r.native_audio = AsyncMock(return_value=None)
        r.mira = AsyncMock()
        pcm = np.full(2400, 1000, dtype="<i2")
        r.mira.render.return_value = pcm
        r.asr = AsyncMock(side_effect=["Eis.", "Unsere Antwort."])
        r.finish_turn = AsyncMock()
        await Room.play_reply(r, "Sag etwas.", "Unsere Antwort.", r.epoch)
        self.assertEqual(
            [c.args for c in r.mira.render.await_args_list],
            [("Unsere Antwort.", "de", 777), ("Unsere Antwort.", "de", 947)],
        )
        self.assertEqual(r.last_voice, "Humaneness Small 1.1")
        self.assertIn(
            {"type": "haru_voice", "voice": "Mira", "engine": r.last_voice},
            [c.args[0] for c in self.socket.send_json.await_args_list],
        )
        self.assertEqual(self.socket.send_bytes.await_args.args[0][4:], pcm.tobytes())

    async def test_unavailable_mira_publishes_only_text_with_no_new_voice(self):
        r = self.room
        r.native_audio = AsyncMock(return_value=None)
        r.mira_audio = AsyncMock(side_effect=RuntimeError("Worker unavailable"))
        r.finish_turn = AsyncMock()
        r.last_voice = "Haru"
        with self.assertLogs("haru.live", level="ERROR"):
            await Room.play_reply(r, "Sag etwas.", "Unsere Antwort.", r.epoch)
        self.socket.send_bytes.assert_not_awaited()
        sent = [c.args[0] for c in self.socket.send_json.await_args_list]
        self.assertEqual(
            [m["type"] for m in sent], ["haru_text_only", "transcript", "notice"]
        )
        self.assertEqual(sent[1]["text"], "Unsere Antwort.")
        self.assertEqual(r.last_voice, "Haru")

    async def test_cancel_during_verification_publishes_nothing(self):
        r = self.room

        async def obsolete(*args):
            r.supersede()
            return None

        r.native_audio = AsyncMock(side_effect=obsolete)
        await Room.play_reply(r, "Wer?", "Maren.", r.epoch)
        self.socket.send_bytes.assert_not_awaited()
        self.socket.send_json.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
