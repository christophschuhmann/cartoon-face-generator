"""Fresh confirmation panel with two unused English voices and 16 new German voice seeds."""

import json
import random
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from common import GROUPS, ROOT, WORK
from generate import task
from prepare import REV
from synthesize import HARD, POS


def main():
    voices = {"amy": ("en_US", "medium"), "alba": ("en_GB", "medium")}
    for voice, (locale, quality) in voices.items():
        dest = ROOT / "assets/piper" / voice
        dest.mkdir(exist_ok=True, parents=True)
        for file in [
            f"{locale}-{voice}-{quality}.onnx",
            f"{locale}-{voice}-{quality}.onnx.json",
            "MODEL_CARD",
        ]:
            p = dest / file
            if not p.exists():
                url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{REV}/en/{locale}/{voice}/{quality}/{file}"
                tmp = p.with_suffix(".partial")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(p)
    rng = random.Random(93811)
    batches = defaultdict(list)
    for group in GROUPS:
        for hard in (False, True):
            for i in range(72):
                english = (
                    group.endswith("please")
                    or group in ("hey", "stop_robby")
                    and i % 3 == 0
                )
                kind = "piper" if english else "silero"
                model = list(voices)[i % 2] if english else "*"
                speaker = model if english else f"r{19000 + i % 16}"
                uid = f"confirm6_{group}_{int(hard)}_{i}"
                phrase = rng.choice((HARD if hard else POS)[group])
                stop = rng.choice(".?!")
                row = dict(
                    id=uid,
                    split="fresh",
                    group=group + ("_conf" if hard else ""),
                    file=str(WORK / "confirmation" / (uid + ".flac")),
                    model=model,
                    engine=kind,
                    voice=kind + ":" + speaker,
                    speaker=speaker,
                    sid=0,
                    phrase=phrase,
                    end=stop,
                    punct=stop,
                    length=rng.uniform(0.80, 1.20),
                    noise=rng.uniform(0.45, 0.80),
                    noise_w=rng.uniform(0.45, 0.80),
                    seed=rng.randrange(2**30),
                )
                batches[kind, model].append(row)
    jobs = [
        (kind, model, rr[i::4])
        for (kind, model), rr in batches.items()
        for i in range(4)
    ]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(task, jobs))
    # Reject exact repetitions emitted by deterministic pseudo-speakers.
    import hashlib
    import soundfile as sf

    def digest(row):
        pcm, sr = sf.read(ROOT / row["file"], dtype="int16")
        assert sr == 16000 and pcm.ndim == 1
        return hashlib.sha256(pcm.tobytes()).digest()

    from features import manifest

    hashes = {
        digest(r)
        for r in manifest(WORK / "held.jsonl") + manifest(WORK / "train.jsonl")
    }
    unique = []
    for rr in batches.values():
        for r in rr:
            h = digest(r)
            if h not in hashes:
                unique.append(r)
                hashes.add(h)
    (WORK / "fresh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in unique))
    print(len(unique), "unique confirmation takes")


if __name__ == "__main__":
    main()
