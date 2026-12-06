"""Verify score parity at every borderline hop and random controls using the CPU deployment graph."""

import json
import numpy as np
from generate import HERE, WORK
from detect_v2 import Listener
from panels import tasks, wave, HOP
from features import manifest


def main():
    report = {}
    for path in [HERE, HERE / "alternate"]:
        detector = Listener(path)
        cfg = detector.c
        key = cfg["checkpoint"]
        report[key] = {}
        thresholds = np.array(
            [cfg["operating_points"][w]["threshold"] for w in cfg["words"]]
        )
        for panel in [cfg.get("calibration_panel", "val"), "new", "legacy", "confirm"]:
            rows = manifest(WORK / (panel + "-meta.jsonl"))
            cases = tasks(panel)
            scores = np.load(WORK / (panel + "-" + key + ".npy"), mmap_mode="r+")
            rng = np.random.default_rng(55051)
            controls = rng.choice(len(scores), size=200, replace=False)
            border = np.any(np.abs(scores - thresholds) < 0.001, axis=1)
            select = border.copy()
            select[controls] = True
            changed = 0
            worst = 0
            start = 0
            for row, case in zip(rows, cases):
                finish = start + row["hops"]
                ix = np.flatnonzero(select[start:finish])
                if len(ix):
                    x, _ = wave(case, "val" if panel in ("val", "crowdval") else "test")
                    padded = np.pad(x, (32000 - HOP, (-len(x)) % HOP))
                    for i in ix:
                        pred = detector.model.run(
                            None, {"pcm": padded[i * HOP : i * HOP + 32000][None]}
                        )[0][0]
                        saved = scores[start + i]
                        changed += int(
                            np.sum((saved >= thresholds) != (pred >= thresholds))
                        )
                        worst = max(worst, float(np.max(np.abs(saved - pred))))
                        scores[start + i] = pred
                start = finish
            scores.flush()
            report[key][panel] = dict(
                borderline_hops=int(border.sum()),
                checked_hops=int(select.sum()),
                decision_disagreements=changed,
                max_abs_error=worst,
            )
            print(key, panel, report[key][panel], flush=True)
    (HERE / "score-parity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
