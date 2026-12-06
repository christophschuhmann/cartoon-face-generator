"""Train two sizes with identical data ordering and optimizer schedule."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import cross_entropy
from data import Dataset, backgrounds
from inventory import training_set
from generate import HERE, WORK
from features import manifest
from network import KeywordNet, Spectrum, spectral_aug


def main():
    a = argparse.ArgumentParser()
    a.add_argument("depth", type=int, choices=[2, 4])
    a.add_argument("--gpu", type=int, default=1)
    a.add_argument("--steps", type=int, default=1700)
    a.add_argument("--batch", type=int, default=48)
    a.add_argument("--workers", type=int, default=5)
    a.add_argument("--resume-step", type=int, default=0)
    a.add_argument("--crowd", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1761)
    np.random.seed(1761)
    torch.cuda.set_device(args.gpu)
    dev = torch.device(f"cuda:{args.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    allnew = manifest(WORK / "new.jsonl")
    if not all(Path(r["file"]).is_file() for r in allnew):
        raise RuntimeError("Run generate.py to completion before fitting")
    rr, stats = training_set()
    if args.depth == 2:
        (HERE / "inventory.json").write_text(json.dumps(stats, indent=2) + "\n")
    bg = backgrounds("train")
    ds = Dataset(
        rr, bg, args.steps * args.batch, 725191 + args.resume_step, crowd=args.crowd
    )
    dl = DataLoader(
        ds,
        batch_size=args.batch,
        num_workers=args.workers,
        prefetch_factor=2,
        pin_memory=True,
    )
    spec = Spectrum().to(dev)
    model = KeywordNet(args.depth).initialize().to(dev)
    model.train()
    if args.resume_step:
        model.load_state_dict(
            torch.load(
                WORK / f"depth{args.depth}-step{args.resume_step}.pt",
                weights_only=True,
                map_location=dev,
            )
        )
    head = list(model.head.parameters()) + list(model.classify.parameters())
    hid = {id(p) for p in head}
    optim = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if id(p) not in hid], lr=0.000065
            ),
            dict(params=head, lr=0.0005),
        ],
        weight_decay=0.025,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=([0.000034, 0.00025] if args.resume_step else [0.000075, 0.00065]),
        total_steps=args.steps,
        pct_start=0.1,
        final_div_factor=60,
    )
    start = time.monotonic()
    running = []
    for step, (x, y) in enumerate(dl, 1):
        x = x.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        db = spectral_aug(spec(x))
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(db)
            loss = cross_entropy(logits, y, label_smoothing=0.018)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optim.step()
        schedule.step()
        running.append(
            torch.stack([loss.detach(), (logits.argmax(dim=-1) == y).float().mean()])
        )
        if step % 100 == 0 or step == args.steps:
            loss_value, acc = torch.stack(running).mean(0).tolist()
            running = []
            print(
                step,
                round(loss_value, 4),
                round(acc, 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step in [args.steps // 2, args.steps]:
            key = f"depth{args.depth}-step{step + args.resume_step}"
            torch.save(model.state_dict(), WORK / (key + ".pt"))
            metrics = dict(
                depth=args.depth,
                step=step + args.resume_step,
                stage_steps=step,
                resumed_from=args.resume_step,
                seconds=time.monotonic() - start,
                training_takes=len(rr),
                training_examples=(step + args.resume_step) * args.batch,
                peak_vram_mib=torch.cuda.max_memory_allocated(dev) / 1048576,
                parameters=sum(p.numel() for p in model.parameters()),
                batch=args.batch,
                device=torch.cuda.get_device_name(dev),
            )
            (HERE / (key + ".json")).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
