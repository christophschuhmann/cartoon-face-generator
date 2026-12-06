"""Replay causal 160-ms hops; tune on validation, compare with the released v2 operating points."""

import argparse
import json
from collections import Counter
import numpy as np
import torch
from common import HERE, ROOT, WORK, PREVIOUS, WORDS, GROUPS, LABELS
from data import backgrounds
from features import manifest, Mixer, seed
from network import KeywordNet
from panels import HOP, MIX, windows, wave
from score import events


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def tasks(split):
    if split == "fresh":
        return [
            (r, v)
            for r in manifest(WORK / "fresh.jsonl")
            for v in ("clean", "mixed", "crowded")
        ]
    if split == "regression":
        return [
            (r, v)
            for r in manifest(PREVIOUS / "confirm.jsonl")
            for v in ("clean", "mixed", "crowded")
        ]
    rows = [r for r in manifest(WORK / "held.jsonl") if r["split"] == split]
    if split == "val":
        # Include the previous, more demanding German pronunciations during calibration.
        from panels import tasks as previous_tasks

        strata = {}
        for row, view in previous_tasks("crowdval"):
            if view == "clean" and row["group"] in (
                "hey",
                "los",
                "hey_conf",
                "los_conf",
            ):
                strata.setdefault((row["engine"], row["group"]), []).append(row)
        for group in strata.values():
            rows.extend(
                sorted(group, key=lambda r: seed("v3-validation", r["id"]))[:24]
            )
    bg = backgrounds(split) + manifest(WORK / f"english-{split}.jsonl")
    # Both releases hear the identical English/German ordinary speech and ESC background.
    MIX[split] = Mixer(bg)
    return [(r, v) for r in rows for v in ("clean", "mixed", "crowded")] + [
        (r, "continuous") for r in bg
    ]


def traces(split, keys, gpu):
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    dev = torch.device("cuda", gpu)
    models = {}
    for key in keys:
        model = KeywordNet(
            4 if key == "v2" else int(key[1]), classes=5 if key == "v2" else len(LABELS)
        )
        path = PREVIOUS / "depth4-step4400.pt" if key == "v2" else WORK / (key + ".pt")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models[key] = model.half().float().eval().to(dev)
    items = tasks(split)
    meta = []
    scores = {k: [] for k in keys}
    with torch.inference_mode():
        for i in range(0, len(items), 16):
            parts = []
            for row, view in items[i : i + 16]:
                x, end = wave(
                    (row, view), split if split in ("val", "test") else "test"
                )
                db = windows(x)
                s = np.lib.stride_tricks.sliding_window_view(db, 198, axis=0)[
                    ::16
                ].transpose(0, 2, 1)
                assert len(s) == int(np.ceil(len(x) / HOP))
                parts.append(s)
                meta.append(
                    dict(
                        id=row["id"],
                        group=row["group"],
                        voice=row.get("voice"),
                        engine=row["engine"],
                        view=view,
                        end=end,
                        hops=len(s),
                        seconds=len(x) / 16000,
                    )
                )
            batch = torch.from_numpy(np.concatenate(parts)).to(dev)
            for k, model in models.items():
                width = 2 if k == "v2" else 6
                scores[k].append(
                    torch.cat(
                        [
                            model(x).softmax(-1)[:, 1 : 1 + width]
                            for x in batch.split(96)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            if i % 1024 == 0:
                print(split, i, "/", len(items), flush=True)
    (WORK / (split + "-meta.jsonl")).write_text(
        "".join(json.dumps(r) + "\n" for r in meta)
    )
    for k, out in scores.items():
        np.save(WORK / f"{split}-{k}.npy", np.concatenate(out))


def time_masks(rr):
    lengths = np.array([r["hops"] for r in rr])
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    hop = np.arange(lengths.sum()) - np.repeat(starts, lengths) + 1
    ends = np.repeat([r["end"] if r["end"] is not None else -5 for r in rr], lengths)
    delta = hop * 0.16 - ends
    return starts, hop, delta


def evidence(scores, h, method):
    if len(scores) < h:
        return np.full(len(scores), -1.0)
    windows = np.lib.stride_tricks.sliding_window_view(scores, h)
    reduced = windows.mean(1, dtype=np.float64) if method == "mean" else windows.min(1)
    return np.r_[np.full(h - 1, -1.0), reduced]


def peaks(values, masks, h, method):
    starts, hop, delta = masks
    scores = evidence(values, h, method)
    scores[hop < h] = -1.0

    def max_per_trial(acceptable):
        return np.maximum.reduceat(np.where(acceptable, scores, -1.0), starts)

    return (
        np.maximum.reduceat(scores, starts),
        max_per_trial(delta < -0.24),
        max_per_trial((delta >= -0.24) & (delta <= 1.0)),
    )


def tune(rr, values, masks, j):
    group = np.array([r["group"] for r in rr])
    views = np.array([r["view"] for r in rr])
    bg = views == "continuous"
    pos = group == GROUPS[j]
    hard = group == GROUPS[j] + "_conf"
    other = ~(pos | hard | bg)
    best = None
    for h, method in [(1, "min")] + [
        (h, m) for h in (2, 3, 4, 5) for m in ("min", "mean")
    ]:
        peak, early, allowed = peaks(values[:, j], masks, h, method)
        # Stop only acts on an active recording/reply. Prioritize recall there.
        lower = 0.0
        for mask, ratio in (
            (bg, 0.0),
            (hard, 0.06 if WORDS[j].startswith("stop_") else 0.03),
            (other, 0.003),
        ):
            v = np.sort(peak[mask])
            limit = int(len(v) * ratio)
            if len(v) > limit:
                lower = max(
                    lower,
                    float(np.nextafter(np.float32(v[-limit - 1]), np.float32(2.0))),
                )
        for t in np.unique(np.r_[lower, np.linspace(max(0.02, lower), 0.999, 65)]):
            if t <= 0 or t > 1 or t < lower:
                continue
            correct = (early < t) & (allowed >= t)
            recalls = [
                correct[pos & (views == v)].mean()
                for v in ("clean", "mixed", "crowded")
            ]
            utility = float(0.23 * recalls[0] + 0.31 * recalls[1] + 0.46 * recalls[2])
            rank = (round(utility, 7), -int((peak[hard | other] >= t).sum()), -h)
            if best is None or rank > best[0]:
                best = (
                    rank,
                    dict(
                        hits=h,
                        aggregation=method,
                        threshold=float(t),
                        validation_recall=float(correct[pos].mean()),
                        utility=utility,
                    ),
                )
    if best is None:
        raise RuntimeError("No validation operating point")
    return best[1]


def load(split, key):
    rr = manifest(WORK / (split + "-meta.jsonl"))
    z = np.load(WORK / f"{split}-{key}.npy")
    counts = np.cumsum([r["hops"] for r in rr])
    assert counts[-1] == len(z)
    return rr, np.split(z, counts[:-1])


def freeze(keys):
    runs = {}
    for k in keys:
        rr, z = load("val", k)
        matrix = np.concatenate(z)
        masks = time_masks(rr)
        runs[k] = {w: tune(rr, matrix, masks, j) for j, w in enumerate(WORDS)}

    def utility(k):
        return np.mean([r["utility"] for r in runs[k].values()])

    key = max(keys, key=utility)
    config = dict(
        words=WORDS,
        model="wakewords.onnx",
        window_samples=32000,
        hop_samples=2560,
        sample_rate=16000,
        cooldown_seconds=2,
        checkpoint=key,
        operating_points=runs[key],
    )
    save(HERE / "validation.json", runs)
    save(HERE / "config.json", config)
    print("Frozen", key, runs[key], flush=True)


def report(split):
    configs = {
        "v3": json.loads((HERE / "config.json").read_text()),
        "v2": json.loads((ROOT / "v2/config.json").read_text()),
    }
    audit_path = HERE / "asr-audit.jsonl"
    audited = (
        {r["id"] for r in manifest(audit_path) if r["confirmed"]}
        if split == "test" and audit_path.exists()
        else set()
    )
    result = {}
    for ver, cfg in configs.items():
        key = "v2" if ver == "v2" else cfg["checkpoint"]
        rr, zz = load(split, key)
        res = {}
        for j, w in enumerate(cfg["words"]):
            rule = cfg["operating_points"][w]
            bgalarm = 0
            hours = 0
            delays = []
            groups = Counter()
            hit = Counter()
            fp = Counter()
            human = [0, 0]
            asr_subset = [0, 0]
            for r, z in zip(rr, zz):
                scores = evidence(z[:, j], rule["hits"], rule.get("aggregation", "min"))
                et = events(scores, 1, rule["threshold"])
                if r["view"] == "continuous":
                    bgalarm += len(et)
                    hours += r["seconds"] / 3600
                    continue
                g = r["group"]
                groups[g] += 1
                if r["engine"] == "speech-commands":
                    human[0] += bool(et)
                    human[1] += 1
                if g == GROUPS[j]:
                    groups[r["view"]] += 1
                    if r["id"] in audited:
                        asr_subset[1] += 1
                    if et and -0.24 <= et[0] - r["end"] <= 1.0:
                        hit[r["view"]] += 1
                        if r["id"] in audited:
                            asr_subset[0] += 1
                        delays.append(et[0] - r["end"])
                elif et:
                    fp[g] += 1
            targets = groups[GROUPS[j]]
            hard = GROUPS[j] + "_conf"
            res[w] = dict(
                correct=len(delays),
                targets=targets,
                recall=len(delays) / targets if targets else None,
                views={v: [hit[v], groups[v]] for v in ("clean", "mixed", "crowded")},
                false_hard=[fp[hard], groups[hard]],
                other_command_triggers={
                    k: [fp[g], groups[g]]
                    for k, g in zip(WORDS, GROUPS)
                    if g != GROUPS[j]
                },
                all_non_target=[
                    sum(fp.values()),
                    sum(
                        v
                        for k, v in groups.items()
                        if k not in ("clean", "mixed", "crowded", GROUPS[j])
                    ),
                ],
                human_single_word_negatives=human,
                asr_confirmed_positive=asr_subset,
                background_alarms=bgalarm,
                background_hours=hours,
                median_delay_ms=round(1000 * float(np.median(delays)))
                if delays
                else None,
            )
        result[ver] = res
    save(HERE / f"results-{split}.json", result)
    for k, v in result.items():
        for w, m in v.items():
            print(
                k,
                w,
                m["correct"],
                m["targets"],
                m["false_hard"],
                m["background_alarms"],
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=["trace", "freeze", "report"])
    a.add_argument(
        "--split", choices=["val", "test", "regression", "fresh"], default="val"
    )
    a.add_argument("--keys", nargs="+")
    a.add_argument("--gpu", default=1, type=int)
    args = a.parse_args()
    if args.action == "trace":
        traces(args.split, args.keys, args.gpu)
    elif args.action == "freeze":
        freeze(args.keys)
    else:
        report(args.split)
