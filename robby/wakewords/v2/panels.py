"""Frozen evaluation recipes. All views of one take remain in the same split."""

import numpy as np
from scipy import fft
from generate import ROOT, WORK
from data import originals, backgrounds
from features import manifest, Mixer, read, seed, rms
from acoustic import mel_filters

HOP = 2560


def tasks(panel):
    split = "val" if panel in ("val", "crowdval") else "test"
    if panel in ("val", "crowdval"):
        old = originals(split)
        # Stratify by source and label to represent rare synthesis families.
        by = {}
        for r in old:
            by.setdefault((r["engine"], r["group"]), []).append(r)
        rr = [
            r
            for k in sorted(by)
            for r in sorted(by[k], key=lambda r: seed(r["id"], "calibration"))[:35]
        ]
        rr += [r for r in manifest(WORK / "new.jsonl") if r["split"] == "val"]
        bg = backgrounds("val")
    elif panel == "legacy":
        rr = originals("test")
        for src in ["mms", "fresh", "blind"]:
            rr += [
                r
                for r in manifest(ROOT / f"corpus/{src}.jsonl")
                if r["split"] == "test"
            ]
        bg = backgrounds("test") + manifest(ROOT / "corpus/freshbg.jsonl")
    elif panel == "confirm":
        rr = manifest(WORK / "confirm.jsonl")
        bg = []
    elif panel == "new":
        rr = [r for r in manifest(WORK / "new.jsonl") if r["split"] == "test"]
        bg = manifest(WORK / "new-bg.jsonl")
    else:
        raise ValueError(panel)
    views = (
        ["clean", "mixed", "crowded"]
        if panel in ("new", "crowdval", "confirm")
        else ["clean", "mixed"]
    )
    return [(r, v) for r in rr for v in views] + [(r, "continuous") for r in bg]


MIX = {}


def wave(task, split):
    row, view = task
    if view == "continuous":
        return read(row), None
    if split not in MIX:
        MIX[split] = Mixer(backgrounds(split))
    mix = MIX[split]
    if view != "crowded":
        return mix.scene(row, view, True)
    y, end = mix.scene(row, "clean", True)
    rng = np.random.default_rng(seed(row["id"], "crowded"))
    x = np.abs(y) > max(0.001, np.max(np.abs(y)) * 0.025)
    level = rms(y[x]) if np.any(x) else 0.055
    for engine, snr in [("fleurs", rng.uniform(0, 6)), ("esc50", rng.uniform(4, 12))]:
        options = mix.by[engine]
        b = mix.load(options[rng.integers(len(options))]["file"])
        if len(b) < len(y):
            b = np.tile(b, 1 + len(y) // len(b))
        at = rng.integers(1 + len(b) - len(y))
        b = b[at : at + len(y)]
        y += b * (level * 10 ** (-snr / 20) / rms(b))
    y /= max(1, np.abs(y).max() / 0.97)
    return y, end


def windows(x):
    padded = np.pad(x, (32000 - HOP, (-len(x)) % HOP))
    fr = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]
    z = fft.rfft(fr * np.hanning(401)[:-1].astype("f"), axis=1)
    global BANK
    if BANK is None:
        BANK = mel_filters().T.copy()
    db = np.log10(np.maximum(1e-10, (z.real**2 + z.imag**2) @ BANK)).clip(-10, 2.75)
    return db


BANK = None
