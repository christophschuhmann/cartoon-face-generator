"""Evaluate every real-time hop, store traces for validation-only threshold selection and paired held-out tests."""

import argparse, json, os, time
import numpy as np
import torch
from generate import WORK
from panels import HOP, tasks, wave, windows
from network import KeywordNet


def infer(keys, panel, gpu):
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    dev = torch.device(f"cuda:{gpu}")
    models = {}
    for key in keys:
        model = KeywordNet(int(key[5])).eval()
        model.load_state_dict(
            torch.load(WORK / (key + ".pt"), weights_only=True, map_location="cpu")
        )
        models[key] = model.half().float().to(dev)
    split = "val" if panel in ("val","crowdval") else "test"
    items = tasks(panel)
    meta = []
    outputs = {k: [] for k in keys}
    started = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(items), 16):
            wins = []
            lengths = []
            for row, view in items[i : i + 16]:
                x, end = wave((row, view), split)
                db = windows(x)
                s = np.lib.stride_tricks.sliding_window_view(db, 198, axis=0)[
                    ::16
                ].transpose(0, 2, 1)
                wins.append(s)
                lengths.append(len(s))
                assert len(s) == int(np.ceil(len(x) / HOP))
                meta.append(
                    dict(
                        id=row["id"],
                        group=row["group"],
                        voice=row.get("voice"),
                        engine=row["engine"],
                        phrase=row.get("phrase", ""),
                        end=end,
                        view=view,
                        hops=len(s),
                        seconds=len(x) / 16000,
                    )
                )
            x = torch.from_numpy(np.concatenate(wins)).to(dev)
            for k, model in models.items():
                scores = [
                    model(part).softmax(-1)[:, 1:3].cpu().numpy()
                    for part in x.split(96)
                ]
                outputs[k].append(np.concatenate(scores))
            if i % 1024 == 0:
                print(
                    panel,
                    i,
                    len(items),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    metadata = WORK / (panel + "-meta." + str(os.getpid()) + ".tmp")
    metadata.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta))
    metadata.replace(WORK / (panel + "-meta.jsonl"))
    for k, out in outputs.items():
        np.save(WORK / (panel + "-" + k + ".npy"), np.concatenate(out))
    print(
        "done",
        panel,
        len(items),
        sum(r["hops"] for r in meta),
        time.monotonic() - started,
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("panel", choices=["val", "new", "legacy","crowdval","confirm"])
    a.add_argument("keys", nargs="+")
    a.add_argument("--gpu", type=int, default=1)
    z = a.parse_args()
    infer(z.keys, z.panel, z.gpu)
