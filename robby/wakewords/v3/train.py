"""Warm-start the encoder and old output rows, then fine-tune all parameters on six commands."""

import argparse
import hashlib
import json
import time
from collections import Counter
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from common import HERE, ROOT, WORK, PREVIOUS, LABELS, GROUPS
from data import Dataset, backgrounds
from features import manifest
from inventory import training_set
from network import KeywordNet, Spectrum, spectral_aug


def digest(r):
    # All source files are 16 kHz mono. Hash decoded samples, independent of FLAC metadata.
    wave, sr = sf.read(ROOT / r["file"], dtype="int16")
    assert sr == 16000 and wave.ndim == 1 and len(wave) > 160
    return hashlib.sha256(wave.tobytes()).digest()


def admit():
    old, oldstats = training_set()
    new = manifest(WORK / "new.jsonl")
    real = manifest(WORK / "real-words.jsonl")
    # Preserve the v2 split and keep the new validation/test takes disjoint at waveform level.
    blocked = set()
    held = []
    keep = []
    voices = {
        s: {r["voice"].replace("vctk_de:", "vctk:") for r in new if r["split"] == s}
        for s in ("train", "val", "test")
    }
    assert not (
        voices["train"] & (voices["val"] | voices["test"])
        or voices["val"] & voices["test"]
    )
    for split in ("test", "val"):
        for r in new + real:
            if r["split"] != split:
                continue
            key = digest(r)
            if key not in blocked:
                held.append(r)
                blocked.add(key)
    counts = Counter()
    seen = set(blocked)
    for source, rows in [
        ("v2", old),
        ("new", [r for r in new if r["split"] == "train"]),
        ("real", [r for r in real if r["split"] == "train"]),
    ]:
        for r in rows:
            key = digest(r)
            if key in seen:
                continue
            seen.add(key)
            keep.append(r)
            counts[source, r["group"]] += 1
    for name, rows in [("held", held), ("train", keep)]:
        (WORK / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    stats = {
        "prior_unique": oldstats["all_unique_training_files"],
        "new_generated": dict(Counter(r["split"] for r in new)),
        "admitted": {
            source: {g: counts[source, g] for g in LABELS}
            for source in ("v2", "new", "real")
        },
        "total_admitted": len(keep),
        "held_unique": dict(Counter(r["split"] for r in held)),
    }
    (HERE / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


def model_for(depth):
    model = KeywordNet(depth, classes=len(LABELS))
    previous = PREVIOUS / ("depth4-step4400.pt" if depth == 4 else "depth2-step8300.pt")
    weights = torch.load(previous, map_location="cpu", weights_only=True)
    for field in ("weight", "bias"):
        name = "classify.5." + field
        dest = model.state_dict()[name].clone()
        for old, row in enumerate(("other", "hey", "los", "hey_conf", "los_conf")):
            dest[LABELS.index(row)].copy_(weights[name][old])
        weights[name] = dest
    model.load_state_dict(weights)
    return model


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(5049)
    np.random.seed(5049)
    torch.cuda.set_device(args.gpu)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows = manifest(WORK / "train.jsonl")
    if args.mined:
        chosen = set(json.loads((WORK / "mined-ids.json").read_text()))
        examples = [r for r in rows if r["id"] in chosen]
        assert len(examples) == len(chosen)
        rows += examples * 7
    bg = backgrounds("train") + manifest(WORK / "english-train.jsonl")
    ds = Dataset(
        rows,
        bg,
        args.steps * args.batch,
        812994 + (5200 if args.mined else 0),
        crowd=True,
        labels=LABELS,
        probabilities=[0.10] + [0.49 / 6] * 6 + [0.41 / 6] * 6,
        positives=GROUPS,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        num_workers=args.workers,
        pin_memory=True,
        prefetch_factor=2,
    )
    dev = torch.device("cuda", args.gpu)
    spec = Spectrum().to(dev)
    model = model_for(args.depth).to(dev).train()
    if args.mined:
        model.load_state_dict(
            torch.load(
                WORK / f"d{args.depth}-s5200.pt", weights_only=True, map_location=dev
            )
        )
    head = list(model.head.parameters()) + list(model.classify.parameters())
    ids = {id(p) for p in head}
    optim = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if id(p) not in ids]},
            {"params": head},
        ],
        weight_decay=0.025,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=[0.000027, 0.00019] if args.mined else [0.000047, 0.00052],
        total_steps=args.steps,
        pct_start=0.09,
        final_div_factor=60,
    )
    start = time.monotonic()
    running = []
    for step, (x, y) in enumerate(loader, 1):
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        db = spectral_aug(spec(x))
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(db)
            losses = torch.nn.functional.cross_entropy(
                logits, y, reduction="none", label_smoothing=0.015
            )
            # Continue training on the whole batch. Give extra weight to its hardest third.
            loss = (
                0.76 * losses.mean()
                + 0.24 * losses.topk(max(1, len(y) // 3)).values.mean()
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optim.step()
        schedule.step()
        running.append(
            torch.stack([loss.detach(), (logits.argmax(-1) == y).float().mean()])
        )
        if step % 100 == 0 or step == args.steps:
            print(
                step,
                *torch.stack(running).mean(0).tolist(),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            running.clear()
        if step in (args.steps // 2, args.steps):
            total_step = step + (5200 if args.mined else 0)
            key = f"d{args.depth}-s{total_step}"
            torch.save(model.state_dict(), WORK / (key + ".pt"))
            (HERE / (key + ".json")).write_text(
                json.dumps(
                    dict(
                        step=total_step,
                        stage_steps=step,
                        mined=args.mined,
                        batch=args.batch,
                        presentations=total_step * args.batch,
                        parameters=sum(p.numel() for p in model.parameters()),
                        depth=args.depth,
                        peak_mib=torch.cuda.max_memory_allocated(dev) / 1048576,
                        training_seconds=time.monotonic() - start,
                        device=torch.cuda.get_device_name(dev),
                    ),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--mined", action="store_true")
    a.add_argument("--admit", action="store_true")
    a.add_argument("--depth", type=int, choices=[2, 4], default=4)
    a.add_argument("--gpu", type=int, default=1)
    a.add_argument("--steps", type=int, default=5200)
    a.add_argument("--batch", type=int, default=48)
    a.add_argument("--workers", type=int, default=7)
    args = a.parse_args()
    if args.admit:
        admit()
    else:
        train(args)
