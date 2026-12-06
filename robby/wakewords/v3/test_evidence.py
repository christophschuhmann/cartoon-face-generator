"""Check calibration against independent replay, including boundaries between trials."""

import unittest
import numpy as np
from evaluate_six import evidence, events, peaks, time_masks


class Replay(unittest.TestCase):
    def test_scoring_resets_between_examples(self):
        rows = [
            dict(hops=n, end=e) for n, e in [(3, 0.16), (2, None), (5, 0.64), (7, 0.5)]
        ]
        rng = np.random.default_rng(42)
        streams = [rng.random(r["hops"], dtype=np.float32) for r in rows]
        for aggregation in ("min", "mean"):
            for h in range(1, 6):
                calc = peaks(np.concatenate(streams), time_masks(rows), h, aggregation)
                for j, (r, s) in enumerate(zip(rows, streams)):
                    v = evidence(s, h, aggregation)
                    times = np.arange(1, len(s) + 1) * 0.16
                    end = r["end"] if r["end"] is not None else -5
                    for observed, mask in zip(
                        calc,
                        [
                            np.ones(len(s), bool),
                            times - end < -0.24,
                            (times - end >= -0.24) & (times - end <= 1.0),
                        ],
                    ):
                        self.assertAlmostEqual(
                            observed[j], v[mask].max(initial=-1.0), places=6
                        )

    def test_confirmation_and_cooldown(self):
        scores = np.array([0.8, 0.4, 0.9, 0.9, 0.9] + [0.95] * 20)
        self.assertEqual(events(evidence(scores, 3, "min"), 1, 0.65), [0.8, 2.88])
        self.assertEqual(events(evidence(scores, 3, "mean"), 1, 0.65), [0.48, 2.56])


if __name__ == "__main__":
    unittest.main()
