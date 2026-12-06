"""Subtract strongly matching playback leakage using the browser's DAC sample clock."""

import numpy as np


class PlaybackReference:
    def __init__(self):
        # Keyed by wire reply ID; offsets remain relative to the first PCM sample.
        self.tracks = {}
        self.last_id = self.last_end = self.trailing = 0
        self.aligned_id = self.next_sample = 0

    def add(self, reply, samples):
        start, saved = self.tracks.pop(reply, (0, np.empty(0, np.int16)))
        window = np.concatenate((saved, samples))
        discard = max(0, window.size - 6 * 24000)
        self.tracks[reply] = start + discard, window[discard:]
        if len(self.tracks) > 2:
            del self.tracks[next(iter(self.tracks))]

    def clean(self, raw, reply, offset, *, playback=None):
        n = len(raw) // 2
        if reply > 0 and offset >= 0:
            self.last_id, self.last_end, self.trailing = (
                reply,
                offset + round(n * 1.5),
                0,
            )
        elif self.last_id and self.trailing < 3200:
            reply, offset = self.last_id, self.last_end
            self.last_end += round(n * 1.5)
            self.trailing += n
        else:
            return raw
        aligned = self.next_sample if self.aligned_id == reply else None
        self.aligned_id = 0
        if not 0 < n <= 1024 or (n < 96 and aligned is None):
            return raw
        mic = np.frombuffer(raw, "<i2").astype(np.float32)
        power = float(mic @ mic)
        if power < n * 9:
            return raw
        if playback is not None:
            # Inkling already retains the entire current reply resampled to 16 kHz.
            # DAC positions can be far behind the synthesis head during long replies.
            if reply != playback.rid or not playback.n16 or offset < 0:
                return raw
            center = round(offset / 1.5)
            left = max(0, center - 3200)
            right = min(playback.n16, center + n + 960)
            if n < 96:
                left = max(left, aligned - 4)
                right = min(right, aligned + n + 6)
            ref = playback.audio[left:right] * 32767.
            first = 0
        else:
            track = self.tracks.get(reply)
            if track is None:
                return raw
            first, samples = track
            left = max(0, offset - first - 4800)
            right = min(samples.size, offset - first + round(n * 1.5) + 1440)
            if n < 96:
                left = max(left, aligned - first - 6)
                right = min(right, aligned - first + round(n * 1.5) + 9)
            if right - left < n * 1.5:
                return raw
            ref = samples[left:right].astype(np.float32)
            ref = ref[: ref.size // 3 * 3].reshape(-1, 3)
            ref = np.column_stack((ref[:, 0], (ref[:, 1] + ref[:, 2]) * 0.5)).ravel()
        if ref.size < n:
            return raw
        dot = np.correlate(ref, mic, "valid")
        squared = np.r_[0.0, np.cumsum(ref * ref, dtype=np.float64)]
        energy = squared[n:] - squared[:-n]
        correlation2 = dot.astype(np.float64) ** 2 / (power * np.maximum(energy, 1.0))
        index = int(np.argmax(correlation2))
        if correlation2[index] < 0.50 or energy[index] < n * 16:
            return raw
        gain = dot[index] / energy[index]
        # Remove the aligned copy only. Independent near-end speech in the
        # same packet stays in the residual and can still interrupt Robby.
        residual = mic - gain * ref[index : index + n]
        fit_accepted = correlation2[index] >= 0.85
        if n >= 96 and index >= 2 and index + n + 2 <= len(ref):
            # Browser resampling introduces fractional delay and phase changes.
            # Fit on alternate 2 ms blocks; require improvement on held-out audio.
            taps = np.lib.stride_tricks.sliding_window_view(
                ref[index - 2 : index + n + 2], 5
            )
            train = (np.arange(n) // 32) % 2 == 0
            x = taps[train]
            gram = x.T @ x
            ridge = max(1.0, np.trace(gram) * 1.0e-5)
            weights = np.linalg.solve(gram + np.eye(5) * ridge, x.T @ mic[train])
            proposed = mic - taps @ weights
            if np.sum(abs(weights)) <= max(2.5 * abs(gain), 0.02) and np.mean(
                proposed[~train] ** 2
            ) < min(np.mean(residual[~train] ** 2), 0.12 * np.mean(mic[~train] ** 2)):
                residual = proposed
                fit_accepted = True
        if not fit_accepted:
            return raw
        self.aligned_id = reply
        self.next_sample = left + index + n if playback is not None else first + left + round((index + n) * 1.5)
        if np.mean(residual**2) < min(32.0**2, power / n * 0.001):
            return bytes(len(raw))
        return np.rint(residual).clip(-32768, 32767).astype("<i2").tobytes()
