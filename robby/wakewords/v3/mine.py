"""Find real classifier errors among training takes before an optional final fine-tune."""

import json
import os
from collections import defaultdict
import numpy as np
import torch
from common import HERE, WORK, GROUPS, LABELS
from data import backgrounds
from features import manifest, seed, Mixer
from network import KeywordNet
from panels import HOP, windows


def main():
    torch.set_num_threads(1)
    model = KeywordNet(4, classes=len(LABELS))
    model.load_state_dict(
        torch.load(WORK / "d4-s5200.pt", weights_only=True, map_location="cpu")
    )
    device = torch.device("cuda", int(os.getenv("WAKE_MAIN_GPU", "1")))
    model.eval().to(device)
    strata = defaultdict(list)
    for r in manifest(WORK / "train.jsonl"):
        assert r["split"] == "train"
        strata[r["group"]].append(r)
    mixer = Mixer(backgrounds("train") + manifest(WORK / "english-train.jsonl"))
    scores = defaultdict(list)
    with torch.inference_mode():
        for group, rr in strata.items():
            rows = sorted(rr, key=lambda r: seed("v3-mining", r["id"]))[:750]
            for i in range(0, len(rows), 24):
                feats = []
                lengths = []
                for r in rows[i : i + 24]:
                    x, end = mixer.scene(r, "mixed", True)
                    db = windows(x)
                    allwins = np.lib.stride_tricks.sliding_window_view(db, 198, axis=0)[
                        ::16
                    ].transpose(0, 2, 1)
                    ts = (np.arange(len(allwins)) + 1) * HOP / 16000
                    # Include a few hops before the phrase ends to mine premature false activations.
                    mask = (ts >= end - (0.12 if group in GROUPS else 0.72)) & (
                        ts <= end + 0.65
                    )
                    segment = allwins[mask]
                    if not len(segment):
                        segment = allwins[-1:]
                    feats.append(segment)
                    lengths.append(len(segment))
                batch = torch.from_numpy(np.concatenate(feats)).to(device)
                pred = (
                    torch.cat([model(x).softmax(-1)[:, 1:7] for x in batch.split(96)])
                    .cpu()
                    .numpy()
                )
                for r, z in zip(
                    rows[i : i + 24],
                    np.split(pred, np.cumsum(lengths)[:-1]),
                    strict=True,
                ):
                    value = (
                        1 - z[:, GROUPS.index(group)].max()
                        if group in GROUPS
                        else z.max()
                    )
                    scores[group].append((float(value), r["id"]))
    # Limit mining to each group's worst fifth, retaining the original population in every subsequent epoch.
    picked = {
        uid
        for rr in scores.values()
        for _, uid in sorted(rr, reverse=True)[: max(1, len(rr) // 5)]
    }
    (WORK / "mined-ids.json").write_text(json.dumps(sorted(picked)))
    (HERE / "mining.json").write_text(
        json.dumps(
            {
                g: {"screened": len(v), "selected": sum(uid in picked for _, uid in v)}
                for g, v in scores.items()
            },
            indent=2,
        )
        + "\n"
    )
    print("Mined", len(picked), "from", sum(map(len, scores.values())), flush=True)


if __name__ == "__main__":
    main()
