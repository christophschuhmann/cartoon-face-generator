"""Run the v2 ONNX wakeword detector on an audio file. Python dependencies: numpy, scipy, soundfile, onnxruntime."""

import argparse, json, math
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly


class Listener:
    def __init__(self, model_dir=Path(__file__).parent):
        path = Path(model_dir)
        self.c = json.loads((path / "config.json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(path / self.c["model"]), opt, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self):
        self.history = np.zeros(self.c["window_samples"], "f")
        self.pending = np.zeros(0, "f")
        self.samples = 0
        self.recent = {w: [] for w in self.c["words"]}
        self.last = {w: -math.inf for w in self.recent}

    def feed(self, samples):
        if np.ndim(samples) != 1:
            raise ValueError("Expected mono PCM at 16 kHz")
        x = np.concatenate((self.pending, np.asarray(samples, dtype="f")))
        hop = self.c["hop_samples"]
        end = len(x) // hop * hop
        self.pending = x[end:].copy()
        result = []
        for i in range(0, end, hop):
            self.history[:-hop] = self.history[hop:]
            self.history[-hop:] = x[i : i + hop]
            self.samples += hop
            z = self.model.run(["scores"], {"pcm": self.history[None]})[0][0]
            t = self.samples / self.c["sample_rate"]
            events = []
            scores = {}
            for w, s in zip(self.c["words"], z):
                cfg = self.c["operating_points"][w]
                scores[w] = float(s)
                values = self.recent[w]
                values.append(float(s))
                if len(values) > cfg["hits"]:
                    values.pop(0)
                evidence = (
                    sum(values) / len(values)
                    if cfg.get("aggregation") == "mean"
                    else min(values)
                )
                if (
                    len(values) == cfg["hits"]
                    and evidence >= cfg["threshold"]
                    and t - self.last[w] >= self.c["cooldown_seconds"]
                ):
                    self.last[w] = t
                    events.append(w)
            result.append(dict(seconds=t, scores=scores, events=events))
        return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("audio")
    a.add_argument("--models", type=Path, default=Path(__file__).parent)
    args = a.parse_args()
    x, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    x = x.mean(1)
    g = math.gcd(sr, 16000)
    if sr != 16000:
        x = resample_poly(x, 16000 // g, sr // g)
    detector = Listener(args.models)
    for r in detector.feed(np.pad(x, (0, 12800))):
        if r["events"]:
            print(json.dumps(r))
