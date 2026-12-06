"""Run the previous release, using exactly the same files, waveforms and decision cadence."""

import json, sys
from concurrent.futures import ProcessPoolExecutor
from generate import WORK
from panels import tasks, wave, HOP
from detect import Listener
import numpy as np

det = None


def worker(args):
    global det
    if det is None:
        det = Listener()
    row, view, split = args
    x, end = wave((row, view), split)
    det.reset()
    y = det.feed(np.pad(x, (0, (-len(x)) % HOP)))
    return dict(
        id=row["id"],
        view=view,
        end=end,
        group=row["group"],
        phrase=row.get("phrase", ""),
        engine=row["engine"],
        voice=row.get("voice"),
        seconds=len(x) / 16000,
        events={k: [z["seconds"] for z in y if k in z["events"]] for k in det.models},
    )


if __name__ == "__main__":
    import os

    panel = sys.argv[1]
    rr = tasks(panel)
    cached = []
    if panel == "crowdval":
        cached = [
            json.loads(line)
            for line in (WORK / "v1-val.jsonl").read_text().splitlines()
        ]
        rr = [case for case in rr if case[1] == "crowded"]
    with (
        ProcessPoolExecutor(int(os.environ.get("WAKE_EVAL_WORKERS", "6"))) as pool,
        (WORK / ("v1-" + panel + ".jsonl")).open("w") as out,
    ):
        for r in cached:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        for i, r in enumerate(
            pool.map(
                worker,
                [
                    (r, v, "val" if panel in ("val", "crowdval") else "test")
                    for r, v in rr
                ],
                chunksize=4,
            )
        ):
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                print(i, len(rr), flush=True)
    print("done", flush=True)
