import unittest
import numpy as np
from haru_echo import PlaybackReference


class PlaybackLeakageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.source = rng.integers(-12000, 12000, size=32000, dtype=np.int16)
        self.reference = PlaybackReference()
        for chunk in np.array_split(self.source, 10):
            self.reference.add(17, chunk)
        ref = self.source[12000:12480].astype(np.float32).reshape(-1, 3)
        self.echo = (
            np.column_stack((ref[:, 0], (ref[:, 1] + ref[:, 2]) * 0.5)).reshape(-1)
            * 0.26
        )
        self.voice = rng.integers(-300, 300, size=320, dtype=np.int16)

    def test_delayed_echo_removed_and_simultaneous_voice_survives(self):
        raw = np.rint(self.echo + self.voice).astype("<i2").tobytes()
        cleaned = np.frombuffer(
            self.reference.clean(raw, 17, 13440), dtype="<i2"
        ).astype(float)
        self.assertLess(
            np.linalg.norm(cleaned - self.voice), 0.08 * np.linalg.norm(self.voice)
        )

    def test_inkling_uses_played_offset_when_synthesis_is_far_ahead(self):
        from types import SimpleNamespace
        audio=np.zeros(16000*15,np.float32)
        audio[:len(self.source)]=self.source.astype(np.float32)/32767.
        playback=SimpleNamespace(rid=17,n16=len(audio),audio=audio)
        raw=np.rint(.3*self.source[8000:8320]+self.voice).astype('<i2').tobytes()
        cleaned=np.frombuffer(self.reference.clean(raw,17,13440,playback=playback),'<i2')
        self.assertLess(np.linalg.norm(cleaned-self.voice),.08*np.linalg.norm(self.voice))
        self.assertEqual(self.reference.clean(raw,18,13440,playback=playback),raw)

    def test_unrelated_speech_is_unchanged(self):
        raw = self.voice.tobytes()
        self.assertEqual(self.reference.clean(raw, 17, 13440), raw)
        self.assertEqual(self.reference.clean(raw, 18, 13440), raw)

    def test_offsets_after_trimming_and_echo_after_playout(self):
        zeros = np.zeros(144000, np.int16)
        self.reference = PlaybackReference()
        self.reference.add(17, zeros)
        self.reference.add(17, self.source)
        raw = np.rint(self.echo).astype("<i2").tobytes()
        self.reference.clean(bytes(640), 17, 144000 + 13440 - 480)
        cleaned = np.frombuffer(self.reference.clean(raw, 0, -1), dtype="<i2")
        self.assertLessEqual(np.abs(cleaned).max(), 2)


if __name__ == "__main__":
    unittest.main()
