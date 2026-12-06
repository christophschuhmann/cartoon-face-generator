"""Fixed smoke test, authored before threshold selection and independent of the quality panel."""

import json
import numpy as np
import soundfile as sf
from common import HERE, WORK, WORDS
from generate import task
from features import read, trim


def build():
    spoken = [
        "Hey Robby",
        "Los bitte",
        "Stopp Robby",
        "Stopp bitte",
        "Stop please",
        "Go please",
    ]
    items = []
    pieces = []
    offset = 0
    for i, (word, text) in enumerate(zip(WORDS, spoken)):
        model = "thorsten" if i < 4 else "vctk"
        dst = WORK / "smoke" / f"{word}.flac"
        r = dict(
            file=str(dst),
            phrase=text,
            end=".",
            sid=0 if i < 4 else 42,
            seed=861 + i,
            length=1.0,
            noise=0.65,
            noise_w=0.67,
        )
        task(("piper", model, [r]))
        clip = trim(read(r))
        leading = 24000
        trailing = 25600
        start = offset + leading
        end = start + len(clip)
        pieces.extend([np.zeros(leading, "f"), clip, np.zeros(trailing, "f")])
        offset = end + trailing
        items.append(
            dict(
                command=word,
                start_sample=start,
                end_sample=end,
                voice=model,
                speaker_id=r["sid"],
            )
        )
    sf.write(HERE / "six-commands.wav", np.concatenate(pieces), 16000, subtype="PCM_16")
    (HERE / "six-commands.json").write_text(json.dumps(items, indent=2) + "\n")


if __name__ == "__main__":
    build()
