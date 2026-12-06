"""Generate independent takes; reserve a new external voice and separate random identities for evaluation."""

import io
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "32")
os.environ.setdefault("LRU_CACHE_CAPACITY", "32")
from pathlib import Path
from urllib.request import urlretrieve

import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "robo-integration/.runtime/piper-lib"))
from generate_piper import PHRASES, generate
from generate_context import TRAIN, HOLD
from generate_silero import render

WORK = Path(os.environ.get("WAKE_V2_WORK", str(Path.home() / ".cache/robby-wake-v2")))
HERE = Path(__file__).resolve().parent
DATA = WORK / "audio"
DII_REV = "5d740e4e28dce1309080709edf00b7cd84fe522c"
GROUPS = ["hey", "los", "hey_conf", "los_conf", "other"]


def phrases(group, split):
    hey = [
        a + p + b
        for a in ["Hey", "Hej", "He", "Heh"]
        for b in ["Robby", "Robbi", "Robbie"]
        for p in [" ", ", "]
    ]
    hey += ["Hey Robby"] * 8 + ["Hej Robbi"] * 4
    phrases = hey if group == "hey" else PHRASES[group]
    if group == "hey_conf":
        names = [
            "Body",
            "Modi",
            "Dodi",
            "Bobby",
            "Buddy",
            "Hobby",
            "Rudi",
            "Rob",
            "Robin",
            "Ruby",
            "Robbiechen",
            "Nobby",
            "Lotti",
            "Ronny",
            "Tobi",
            "Dobby",
        ]
        phrases = phrases + [a + " " + b for a in ["Hey", "Hej", "Heh"] for b in names]
    if group == "los_conf":
        phrases = phrases + [
            "Bloß bitte",
            "Bloß, bitte",
            "Bloß bitte",
            "Bloß bitte",
            "Gross bitte",
            "Kloß bitte",
            "Los bieten",
            "Los mit dir",
            "Lass bitte",
            "Bitte los",
            "Los danke",
            "Los bittest du",
            "Los mit",
            "Groß, bitte",
        ]
    if group == "los":
        phrases = phrases + [
            "Los bitte",
            "Los, bitte",
            "Los ... bitte",
            "Jetzt los bitte",
            "Dann los bitte",
        ]
    return phrases + (
        (TRAIN if split == "train" else HOLD).get(group, []) if group != "other" else []
    )


def espeak_batch(rows):
    for r in rows:
        path = Path(r["file"])
        if path.is_file():
            continue
        output = subprocess.check_output(
            [
                "espeak-ng",
                "--stdout",
                "-v",
                r["speaker"],
                "-p",
                str(r["pitch"]),
                "-s",
                str(r["pace"]),
                r["phrase"] + r["punct"],
            ]
        )
        audio, rate = sf.read(io.BytesIO(output), dtype="float32")
        import math

        g = math.gcd(rate, 16000)
        tmp = path.with_suffix(".partial")
        sf.write(tmp, resample_poly(audio, 16000 // g, rate // g), 16000, format="FLAC")
        tmp.replace(path)


def task(job):
    kind, model, rows = job
    if kind == "piper":
        return generate((model, rows))
    if kind == "silero":
        render(rows)
    else:
        espeak_batch(rows)
    return len(rows)


def make():
    rng = random.Random(741982)
    rows = []
    kinds = [
        ("train", "piper", ["thorsten", "kerstin", "karlsson"], 2000),
        ("train", "silero", [f"r{i}" for i in range(100, 200)], 100),
        (
            "train",
            "espeak",
            ["de", "de+m1", "de+m3", "de+m5", "de+f1", "de+f3", "de+whisper"],
            240,
        ),
        ("val", "silero", [f"r{i}" for i in range(310, 320)], 50),
        ("test", "silero", [f"r{i}" for i in range(420, 436)], 50),
        ("test", "piper", ["dii"], 440),
    ]
    for split, kind, speakers, n in kinds:
        for speaker in speakers:
            used = set()
            for i in range(n):
                group = (
                    [
                        "hey",
                        "los",
                        "hey_conf",
                        "los_conf",
                        "other",
                        "hey",
                        "los",
                        "hey_conf",
                        "los_conf",
                        "hey",
                    ]
                )[i % 10]
                for attempt in range(60):
                    phrase = rng.choice(phrases(group, split))
                    punct = rng.choice(".!?")
                    if group in ("hey", "los") and rng.random() < 0.19:
                        prefix = rng.choice(
                            ["Na, ", "Und jetzt, ", "Okay, ", "Ach, ", "Also, "]
                            if split == "train"
                            else ["Moment, ", "Alles gut, ", "Na schön, "]
                        )
                        phrase = prefix + phrase
                    if (phrase, punct) not in used or kind != "silero":
                        break
                if kind == "silero" and (phrase, punct) in used:
                    continue
                used.add((phrase, punct))
                uid = f"v2_{split}_{kind}_{speaker}_{i:04d}"
                dst = DATA / split / kind / (uid + ".flac")
                dst.parent.mkdir(parents=True, exist_ok=True)
                rows.append(
                    dict(
                        id=uid,
                        split=split,
                        engine=kind,
                        voice=kind + ":" + speaker,
                        speaker=speaker,
                        group=group,
                        phrase=phrase,
                        punct=punct,
                        end=punct,
                        model=speaker,
                        sid=0,
                        file=str(dst),
                        seed=rng.getrandbits(30),
                        length=rng.uniform(0.72, 1.35),
                        noise=rng.uniform(0.30, 0.87),
                        noise_w=rng.uniform(0.33, 0.86),
                        pitch=rng.randrange(32, 76),
                        pace=rng.randrange(130, 223),
                    )
                )
    return rows


def main():
    rows = make()
    WORK.mkdir(exist_ok=True, parents=True)
    (WORK / "new.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    p = ROOT / "assets/piper/dii"
    p.mkdir(parents=True, exist_ok=True)
    for name in ["dii_de-DE.onnx", "dii_de-DE.onnx.json", "README.md"]:
        if not (p / name).exists():
            tmp = p / (name + ".partial")
            urlretrieve(
                f"https://huggingface.co/Phoonnx/pipertts_de-DE_dii/resolve/{DII_REV}/{name}",
                tmp,
            )
            tmp.replace(p / name)
    jobs = []
    for kind in ["silero", "piper", "espeak"]:
        for mod in (
            sorted({r["model"] for r in rows if r["engine"] == kind})
            if kind == "piper"
            else ["*"]
        ):
            batch = [
                r
                for r in rows
                if r["engine"] == kind and (mod == "*" or r["model"] == mod)
            ]
            parts = 12 if kind == "silero" else 3
            jobs.extend((kind, mod, batch[k::parts]) for k in range(parts))
    rng = random.Random(87)
    rng.shuffle(jobs)
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(12) as pool:
        futures = [pool.submit(task, j) for j in jobs]
        for fut in as_completed(futures):
            print("completed shard", fut.result(), flush=True)
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    main()
