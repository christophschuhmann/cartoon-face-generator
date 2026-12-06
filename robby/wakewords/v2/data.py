"""Waveform sampling and train-only augmentation; isolate all evaluation background recordings."""

from functools import lru_cache

import numpy as np
from scipy import signal
from generate import ROOT
from features import manifest, read, trim, rms, seed

LABELS = ["other", "hey", "los", "hey_conf", "los_conf"]


def originals(split):
    rows = []
    for src in ["native", "phonetic", "context", "hv", "hvextra", "silero", "accent"]:
        rr = [r for r in manifest(ROOT / f"corpus/{src}.jsonl") if r["split"] == split]
        if src in ["hv", "hvextra", "silero", "accent"]:
            ok = {
                x["id"]
                for x in manifest(ROOT / f"reports/{src}-asr.jsonl")
                if x["accepted"]
            }
            rr = [r for r in rr if r["id"] in ok]
        rows.extend(rr)
    return rows


def backgrounds(split):
    return [
        r
        for f in sorted((ROOT / "corpus/background").glob("*.jsonl"))
        for r in manifest(f)
        if r["split"] == split
    ]


def slice_noise(x, n, rng):
    if len(x) < n:
        x = np.tile(x, 1 + n // len(x))
    a = rng.integers(len(x) - n + 1)
    return x[a : a + n]


@lru_cache(maxsize=256)
def speechfile(path):
    return trim(read({"file": path}))


@lru_cache(maxsize=32)
def bgfile(path):
    return read({"file": path})


def randcrop(x, n, rng):
    return slice_noise(x, n, rng).copy()


class Dataset:
    def __init__(self, rows, bg, size, base, crowd=False, *, labels=LABELS, probabilities=None, positives=("hey","los")):
        self.labels = labels
        self.probabilities = probabilities if probabilities is not None else [0.12, 0.235, 0.215, 0.215, 0.215]
        self.positives = positives
        self.crowd = crowd
        self.base = base
        self.size = size
        self.pools = {}
        for g in self.labels:
            by = {}
            for r in rows:
                if r["group"] == g:
                    family = r["engine"].split("-")[0]
                    by.setdefault(family, []).append(r)
            self.pools[g] = list(by.values())
        self.bg = {k: [r for r in bg if r["engine"] == k] for k in ["esc50", "fleurs"]}

    def noise(self, n, rng, source=None):
        rr = self.bg[source or ("esc50" if rng.random() < 0.48 else "fleurs")]
        return randcrop(bgfile(rr[rng.integers(len(rr))]["file"]), n, rng)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = np.random.default_rng(seed(self.base, idx))
        group = rng.choice(self.labels, p=self.probabilities)
        pools = self.pools[group]
        if rng.random() < 0.5:
            pool = pools[rng.integers(len(pools))]
        else:
            pool = pools[
                rng.choice(
                    len(pools),
                    p=np.array([len(p) for p in pools]) / sum(map(len, pools)),
                )
            ]
        row = pool[rng.integers(len(pool))]
        x = speechfile(row["file"])
        # A speed / pitch perturbation plus independent shifts of the mel bands in training.
        if rng.random() < 0.78:
            x = np.interp(
                np.arange(0, len(x), rng.uniform(0.77, 1.30)), np.arange(len(x)), x
            ).astype("f")
        if rng.random() < 0.40:
            # Early discrete reflections plus a diffuse exponentially decaying reverberant tail.
            length = rng.integers(600, 3800)
            h = np.zeros(length, "f")
            h[0] = 1.0
            indices = rng.integers(60, length, size=22)
            np.add.at(
                h,
                indices,
                rng.uniform(-0.45, 0.50, len(indices))
                * np.exp(-indices / (length * 0.36)),
            )
            h += rng.normal(0, 0.012, length).astype("f") * np.exp(
                -np.arange(length) / (length * 0.24)
            )
            x = signal.fftconvolve(x, h).astype("f")[: len(x) + 640]
        gain = rng.uniform(0.035, 0.145) / rms(x)
        wave = np.zeros(32000, "f")
        trailing = int(16000 * rng.uniform(-0.025, 0.48))
        if group in self.positives and rng.random() < 0.09:
            # Force genuinely incomplete prefixes into the negative class.
            x = x[: max(300, int(len(x) * rng.uniform(0.18, 0.50)))]
            group = "other"
        if group == "other" and rng.random() < 0.45:
            wave = self.noise(32000, rng) * rng.uniform(0.4, 1.3)
        else:
            end = 32000 - trailing
            start = end - len(x)
            left, right = max(start, 0), min(end, 32000)
            if right > left:
                wave[left:right] = x[left - start : right - start] * gain
            # Include uninterrupted speech immediately before/after a complete command.
            if rng.random() < 0.30:
                neigh = self.noise(32000, rng, "fleurs")
                neigh *= float(
                    np.clip(gain * rms(x) / rms(neigh), 0.05, 9)
                ) * rng.uniform(0.42, 1.1)
                if start > 0:
                    wave[:start] += neigh[:start]
                if end < 32000:
                    wave[end:] += neigh[end:]
        if self.crowd and rng.random() < 0.58:
            active = np.abs(wave) > max(0.0005, np.abs(wave).max() * 0.03)
            level = rms(wave[active]) if np.any(active) else 0.045
            # Always present competing speech, optionally a second independent sound source.
            for src, snr in [
                ("fleurs", rng.uniform(-4, 12)),
                ("esc50", rng.uniform(1, 16)),
            ]:
                if src == "esc50" and rng.random() < 0.20:
                    continue
                interference = self.noise(len(wave), rng, src)
                wave += interference * (level * 10 ** (-snr / 20) / rms(interference))
        elif rng.random() < 0.82:
            bed = self.noise(len(wave), rng)
            snr = rng.uniform(0, 26) if rng.random() < 0.90 else rng.uniform(-5, 5)
            level = max(0.02, rms(wave)) * 10 ** (-snr / 20)
            wave += bed * (level / rms(bed))
        if rng.random() < 0.28:
            wave += rng.normal(0, 10 ** rng.uniform(-3.3, -1.85), len(wave)).astype("f")
        if rng.random() < 0.32:
            hi = rng.uniform(1850, 6900)
            lo = rng.uniform(55, 420)
            sos = signal.butter(2, [lo, hi], fs=16000, btype="bandpass", output="sos")
            wave = signal.sosfilt(sos, wave).astype("f")
        if rng.random() < 0.18:
            # Nonlinear microphone overload and telephony-style companding/quantization.
            drive = rng.uniform(1.7, 9)
            wave = np.tanh(wave * drive) / drive
            mu = 255.0
            z = np.sign(wave) * np.log1p(mu * np.abs(wave)) / np.log1p(mu)
            z = np.round(z * 127) / 127
            wave = np.sign(z) * np.expm1(np.abs(z) * np.log1p(mu)) / mu
        if rng.random() < 0.13:
            t = rng.integers(0, 31600)
            wave[t : t + rng.integers(80, 400)] *= rng.uniform(0, 0.15)
        wave *= 10 ** rng.uniform(-0.65, 0.24)
        return np.clip(wave, -0.999, 0.999).astype("f"), self.labels.index(group)
