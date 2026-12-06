"""Choose thresholds on validation alone, then count events against the previous release on untouched trials."""

import argparse
from collections import defaultdict
import json
import numpy as np
from generate import HERE, WORK, ROOT
from features import manifest

WORDS = ["hey_robby", "los_bitte"]
GROUPS = ["hey", "los"]


def dump(file, data):
    file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def traces(panel, key):
    rr = manifest(WORK / (panel + "-meta.jsonl"))
    matrix = np.load(WORK / (panel + "-" + key + ".npy"), mmap_mode="r")
    stops = np.cumsum([r["hops"] for r in rr])
    assert stops[-1] == len(matrix)
    return rr, np.split(matrix, stops[:-1])


def events(scores, h, thr):
    start = 0
    last = -999
    out = []
    for ix, value in enumerate(scores, 1):
        start = start + 1 if value >= thr else 0
        if start >= h and (ix - last) * 0.16 >= 2:
            out.append(round(ix * 0.16, 3))
            last = ix
    return out


def metric(rr, j):
    word = WORDS[j]
    g = GROUPS[j]
    bg = [r for r in rr if r["view"] == "continuous"]
    pos = [r for r in rr if r["group"] == g]
    hard = [r for r in rr if r["group"] == g + "_conf"]
    other = [
        r
        for r in rr
        if r["view"] != "continuous" and r["group"] not in (g, g + "_conf")
    ]

    def ev(r):
        return r["events"][word]

    def hit(r):
        return bool(ev(r) and -0.24 <= ev(r)[0] - r["end"] <= 1)

    def sub(rows):
        return [sum(hit(r) for r in rows), len(rows)]

    delays = [1000 * (ev(r)[0] - r["end"]) for r in pos if hit(r)]
    return dict(
        positive=sub(pos),
        hard=[sum(bool(ev(r)) for r in hard), len(hard)],
        background=[sum(len(ev(r)) for r in bg), sum(r["seconds"] for r in bg) / 3600],
        other=[sum(bool(ev(r)) for r in other), len(other)],
        median_delay_ms=round(float(np.median(delays)), 1) if delays else None,
        by_view={
            k: sub([r for r in pos if r["view"] == k])
            for k in sorted({r["view"] for r in pos})
        },
        by_engine={
            k: sub([r for r in pos if r["engine"] == k])
            for k in sorted({r["engine"] for r in pos})
        },
    )


def select(key, j, baseline, panel="val"):
    rows, probs = traces(panel, key)
    crowded = panel == "crowdval"
    views = np.array([r["view"] for r in rows])
    group = GROUPS[j]
    best = None
    bg = np.array([r["view"] == "continuous" for r in rows])
    pos = np.array([r["group"] == group for r in rows])
    hard = np.array([r["group"] == group + "_conf" for r in rows])
    other = ~(pos | bg | hard)
    engines = np.array([r["engine"] for r in rows])
    masks = [pos & (engines == e) for e in set(engines[pos])]
    for h in [1, 2, 3, 4]:
        early = []
        allow = []
        peak = []
        for r, z in zip(rows, probs):
            q = (
                np.lib.stride_tricks.sliding_window_view(z[:, j], h).min(1)
                if len(z) >= h
                else np.array([])
            )
            ts = (h + np.arange(len(q))) * 0.16
            peak.append(q.max(initial=-1.0))
            end = r["end"] if r["end"] is not None else -5
            early.append(q[ts < end - 0.24].max(initial=-1.0))
            allow.append(q[(ts >= end - 0.24) & (ts <= end + 1)].max(initial=-1.0))
        peak = np.array(peak)
        early = np.array(early)
        allow = np.array(allow)
        # Compare actual trigger counts (background can fire repeatedly) at the final threshold.
        thresholds = np.unique(
            np.r_[
                np.linspace(0.01, 0.995, 100),
                np.nextafter(peak[bg | other | hard], np.float32(2)),
                0.999999,
            ]
        )
        caps = (
            baseline["background"][0],
            min(baseline["hard"][0], int((0.04 if crowded else 0.015) * hard.sum())),
            min(baseline["other"][0], int((0.005 if crowded else 0.003) * other.sum())),
        )
        for t in thresholds:
            t = float(t)
            if (
                t <= 0
                or t >= 1
                or (peak[bg] >= t).sum() > caps[0]
                or (peak[hard] >= t).sum() > caps[1]
                or (peak[other] >= t).sum() > caps[2]
            ):
                continue
            correct = (early < t) & (allow >= t)
            util = 0.64 * correct[pos].mean() + 0.36 * np.mean(
                [correct[m].mean() for m in masks]
            )
            if crowded:
                # The always-listening profile must also work in double-talk.
                util = 0.60 * util + 0.40 * correct[pos & (views == "crowded")].mean()
            # Prefer fewer false triggers, then fewer confirmations, on an exact utility tie.
            rank = (round(float(util), 8), -int((peak[hard] >= t).sum()), -h)
            if best is not None and rank <= best[0]:
                continue
            exact = sum(
                len(events(z[:, j], h, t))
                for r, z in zip(rows, probs)
                if r["view"] == "continuous" and np.max(z[:, j]) >= t
            )
            if exact > caps[0]:
                continue
            best = (
                rank,
                dict(
                    hits=h,
                    threshold=t,
                    utility=float(util),
                    validation_recall=float(correct[pos].mean()),
                    validation_false_hard=int((peak[hard] >= t).sum()),
                    validation_false_other=int((peak[other] >= t).sum()),
                    validation_background_alarms=exact,
                ),
            )
    if best is None:
        raise RuntimeError("No feasible operating point")
    return best[1]


def freeze(keys, panel="val"):
    baseline = manifest(WORK / ("v1-" + panel + ".jsonl"))
    trials = {}
    for key in keys:
        trials[key] = {
            w: select(key, j, metric(baseline, j), panel) for j, w in enumerate(WORDS)
        }
        print(key, trials[key], flush=True)
    key = max(keys, key=lambda k: np.mean([s["utility"] for s in trials[k].values()]))
    config = dict(
        checkpoint=key,
        calibration_panel=panel,
        words=WORDS,
        window_samples=32000,
        hop_samples=2560,
        sample_rate=16000,
        cooldown_seconds=2,
        model="wakewords.onnx",
        operating_points=trials[key],
    )
    dump(
        HERE / "validation.json",
        dict(
            candidates=trials,
            baseline={w: metric(baseline, j) for j, w in enumerate(WORDS)},
            selected=key,
        ),
    )
    dump(HERE / "config.json", config)
    alt = HERE / "alternate"
    alt.mkdir(exist_ok=True)
    other_keys = [k for k in keys if k[5] != key[5]]
    alt_key = max(
        other_keys, key=lambda k: np.mean([s["utility"] for s in trials[k].values()])
    )
    dump(
        alt / "config.json",
        {**config, "checkpoint": alt_key, "operating_points": trials[alt_key]},
    )


def compare(panel, folder=HERE):
    c = json.loads((folder / "config.json").read_text())
    rr, scores = traces(panel, c["checkpoint"])
    if panel == "legacy":
        old = [
            {**r, "events": r["events"]["default"]}
            for p in ["original", "fresh", "pronunciation", "blind"]
            for r in manifest(ROOT / f"reports/field-{p}-final.jsonl")
        ]
    else:
        old = manifest(WORK / ("v1-" + panel + ".jsonl"))
    by = {(r["id"], r["view"]): r for r in old}
    before = []
    after = []
    for r, z in zip(rr, scores):
        match = by[(r["id"], r["view"])]
        assert (r["end"] is None and match["end"] is None) or abs(
            r["end"] - match["end"]
        ) < 1e-6
        before.append(match)
        after.append(
            {
                **r,
                "events": {
                    w: events(
                        z[:, j],
                        c["operating_points"][w]["hits"],
                        c["operating_points"][w]["threshold"],
                    )
                    for j, w in enumerate(WORDS)
                },
            }
        )
    out = {}
    for k, data in [("v1", before), ("v2", after)]:
        out[k] = {w: metric(data, j) for j, w in enumerate(WORDS)}
        for w, g in zip(WORDS, GROUPS):
            tab = defaultdict(lambda: [0, 0])
            for r in data:
                if r["group"] != g + "_conf":
                    continue
                t = tab[r["phrase"].lower().replace(",", "")]
                t[0] += int(bool(r["events"][w]))
                t[1] += 1
            out[k][w]["confusables"] = dict(tab)
    intervals = {}
    for j, w in enumerate(WORDS):
        clusters = defaultdict(list)
        for a, b in zip(before, after):
            if a["group"] != GROUPS[j]:
                continue

            def hit(z):
                ev = z["events"][w]
                return int(bool(ev) and -0.24 <= ev[0] - z["end"] <= 1.0)

            clusters[a.get("voice") or a["engine"]].append(hit(b) - hit(a))
        if clusters:
            cluster = np.array([(sum(v), len(v)) for v in clusters.values()])
            rng = np.random.default_rng(5509)
            counts = cluster[
                rng.integers(len(cluster), size=(12000, len(cluster)))
            ].sum(1)
            intervals[w] = dict(
                voice_clusters=len(cluster),
                pp95=np.round(
                    100 * np.percentile(counts[:, 0] / counts[:, 1], [2.5, 97.5]), 2
                ).tolist(),
            )
    if panel == "legacy":
        confirmed = {
            r["id"]
            for source in ["native", "hv", "accent", "silero", "mms", "fresh", "blind"]
            for r in manifest(ROOT / f"reports/{source}-asr.jsonl")
            if r["accepted"]
        }
        for k, rs in [("v1", before), ("v2", after)]:
            for j, w in enumerate(WORDS):
                out[k][w]["asr_confirmed_positive"] = metric(
                    [r for r in rs if r["id"] in confirmed], j
                )["positive"]
    audit_file = HERE / (
        "confirm-asr.jsonl" if panel == "confirm" else "test-asr.jsonl"
    )
    if panel in ("confirm", "new") and audit_file.exists():
        confirmed = {r["id"] for r in manifest(audit_file) if r["confirmed"]}
        for k, rows in [("v1", before), ("v2", after)]:
            for j, w in enumerate(WORDS):
                checked = [
                    r for r in rows if r["id"] in confirmed and r["group"] == GROUPS[j]
                ]
                out[k][w]["asr_confirmed_positive"] = metric(checked, j)["positive"]
    npairs = len(before)
    dump(
        folder / ("results-" + panel + ".json"),
        dict(trials=npairs, paired_recall_change=intervals, **out),
    )
    for k, v in out.items():
        print(
            k,
            {w: (z["positive"], z["hard"], z["background"]) for w, z in v.items()},
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=["freeze", "freeze-crowd", "compare"])
    a.add_argument("args", nargs="+")
    z = a.parse_args()
    if z.action == "freeze-crowd":
        freeze(z.args, "crowdval")
    elif z.action == "freeze":
        freeze(z.args)
    else:
        for p in z.args:
            compare(p)
            compare(p, HERE / "alternate")
