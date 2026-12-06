"""Measure sensitivity to the start phase of a phrase relative to streaming hops."""

import json
import numpy as np
import soundfile as sf
from common import HERE
from detect_v2 import Listener


def main():
    x, sr = sf.read(HERE / "six-commands.wav", dtype="float32")
    assert sr == 16000
    expected = json.loads((HERE / "six-commands.json").read_text())
    listener = Listener(HERE)
    rows = []
    for ms in range(0, 160, 20):
        listener.reset()
        events = [
            (r["seconds"], w)
            for r in listener.feed(np.pad(x, (ms * 16, 0)))
            for w in r["events"]
        ]
        hits = {
            r["command"]: any(
                w == r["command"] and -0.24 <= t - r["end_sample"] / sr - ms / 1000 <= 1
                for t, w in events
            )
            for r in expected
        }
        rows.append(dict(start_offset_ms=ms, hits=hits, events=events))
    (HERE / "phase-check.json").write_text(json.dumps(rows, indent=2) + "\n")
    print({r["command"]: sum(s["hits"][r["command"]] for s in rows) for r in expected})


if __name__ == "__main__":
    main()
