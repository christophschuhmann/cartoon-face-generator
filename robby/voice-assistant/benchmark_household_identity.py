"""Offline open-set speaker lookup under TV interference, using synthetic Robby fixtures."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from speaker_teacher import EcapaTeacher, enrollment_reference


def read_clip(folder, name):
    data = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(folder / (name + ".mp3")),
                                    "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1"])
    return enrollment_reference(np.frombuffer(data, "<f4"))


def rms(x):
    return max(1e-8, float(np.sqrt(np.mean(x.astype(np.float64) ** 2))))


def run(folder):
    encoder = EcapaTeacher(device="cpu")
    speakers = ["christoph", "selma", "robert"]
    refs = np.stack([encoder.embed(read_clip(folder, name + "-intro")) for name in speakers])
    alternatives = np.stack([encoder.embed(read_clip(folder, clip)) for clip in
                             ("christoph-apples", "selma-claims-christoph", "robert-stop")])
    background = read_clip(folder, "background")
    rows = []

    def lookup(name, condition, wave):
        vector = encoder.embed(wave)
        first = refs @ vector
        second = alternatives @ vector
        for bank,scores in [("one",first), ("best-of-two",np.maximum(first,second)), ("mean-of-two",(first+second)/2)]:
            order = np.argsort(-scores)
            best, next_best = scores[order[:2]]
            rows.append(dict(expected=name, condition=condition, bank=bank, winner=speakers[order[0]],
                             cosine=round(float(best), 4), margin=round(float(best-next_best), 4),
                             accepted=speakers[order[0]] if best >= .32 else "unknown"))


    for name, clip in zip(speakers, ["christoph-followup", "selma-followup-clear", "robert-followup"]):
        target = read_clip(folder, clip)
        interferer = np.resize(background, len(target))
        lookup(name, "clean", target)
        for sir in (6, 0, -6):
            wave = target + interferer * (rms(target) / rms(interferer) * 10 ** (-sir / 20))
            lookup(name, f"{sir:+} dB", wave)
    for clip in ("background", "background-bananas", "robo-reply"):
        lookup("unknown", clip, read_clip(folder, clip))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.fixtures), indent=2))
