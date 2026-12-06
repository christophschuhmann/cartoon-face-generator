"""Partially fine-tuned multilingual transformer with ordered temporal pooling."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from generate import ROOT  # noqa: F401 -- adds the original training modules to the import path
from acoustic import Acoustic, Block, mel_filters


class Spectrum(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bank", torch.tensor(mel_filters()))
        self.register_buffer("win", torch.hann_window(400))

    def forward(self, wave):
        z = torch.stft(
            wave.float(), 400, 160, window=self.win, center=False, return_complex=True
        )
        return (
            (self.bank @ z.abs().square())
            .clamp_min(1e-10)
            .log10()
            .clamp(-10, 2.75)
            .transpose(1, 2)
        )


class KeywordNet(Acoustic):
    def __init__(self, depth, classes=5):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(depth))
        del self.project
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 96), nn.GELU())
        self.classify = nn.Sequential(
            nn.LayerNorm(6 * 96),
            nn.Dropout(0.18),
            nn.Linear(6 * 96, 128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, classes),
        )

    def forward(self, db):
        mel = (torch.maximum(db, db.amax(dim=(1, 2), keepdim=True) - 8) + 4) / 4
        x = (
            F.gelu(self.conv2(F.gelu(self.conv1(mel.transpose(1, 2))))).transpose(1, 2)
            + self.pos
        )
        for b in self.blocks:
            x = b(x)
        # Keep the end of the rolling window rather than discarding the newest frames.
        x = self.head(x[:, 3:]).reshape(x.size(0), 6, 16, 96).mean(2)
        return self.classify(x.flatten(1))


def spectral_aug(db, gen=None):
    n, t, f = db.shape
    dev = db.device
    # Resample the frequency axis without changing the speed of the spoken command.
    k = torch.empty(n, 1, 1, device=dev).uniform_(0.92, 1.09)
    base = torch.arange(f, device=dev).view(1, 1, -1) * k
    lo = base.long().clamp(max=f - 1).expand(n, t, f)
    hi = (lo + 1).clamp(max=f - 1)
    db = torch.lerp(
        db.gather(2, lo), db.gather(2, hi), (base - base.floor()).expand(n, t, f)
    )
    for axis, maximum in [(2, 9), (1, 12)]:
        dim = db.size(axis)
        pos = torch.arange(dim, device=dev)[None, :]
        start = torch.randint(dim, (n, 1), device=dev)
        width = torch.randint(maximum + 1, (n, 1), device=dev)
        mask = (pos >= start) & (pos < start + width)
        db = torch.where(
            mask[:, None, :] if axis == 2 else mask[:, :, None],
            db.mean((1, 2), keepdim=True),
            db,
        )
    return db


class PCMModel(nn.Module):
    def __init__(self, model, command_count=2):
        super().__init__()
        self.model = model
        self.command_count = command_count
        basis = np.fft.rfft(np.eye(400), axis=0) * np.hanning(401)[:-1][None, :]
        self.register_buffer(
            "fft",
            torch.tensor(
                np.concatenate([basis.real, basis.imag])[:, None, :],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("bank", torch.tensor(mel_filters()))

    def forward(self, pcm):
        z = F.conv1d(pcm[:, None], self.fft, stride=160)
        db = (
            torch.log(
                (self.bank @ (z[:, :201].square() + z[:, 201:].square())).clamp(
                    min=1e-10
                )
            )
            / 2.302585093
        )
        return self.model(db.clamp(-10, 2.75).transpose(1, 2)).softmax(-1)[:, 1 : 1 + self.command_count]
