"""Generate deterministic bilingual commands, hard negatives and separate voice partitions."""

import argparse
import json
import random
import shutil
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from common import ROOT, WORK, GROUPS
from generate import task
from prepare import REV
from features import manifest

POS = {
    "hey": ["Hey Robby", "Hey, Robbie", "Hey Robbi", "Hej Robby", "Hey, Robby"],
    "los": ["Los bitte", "Los, bitte", "Los bitte", "Los ... bitte"],
    "stop_robby": [
        "Stopp Robby",
        "Stop Robbie",
        "Stopp, Robbi",
        "Stop, Robby",
        "Stopp Robbie",
    ],
    "stop_bitte": ["Stopp bitte", "Stop bitte", "Stopp, bitte", "Stop, bitte"],
    "stop_please": ["Stop please", "Stop, please", "Stop please", "Stop ... please"],
    "go_please": ["Go please", "Go, please", "Go please", "Go ... please"],
}
HARD = {
    "hey": [
        "Hey Body",
        "Hey Bobby",
        "Hey Hobby",
        "Hey Ruby",
        "Hey Modi",
        "Hey Dodi",
        "Hey Robin",
        "Hey Toby",
        "Hey Buddy",
        "Hey Robert",
        "Hallo Robby",
        "Robby hey",
        "Hey",
        "Robby",
        "Hey Rocky",
        "Hey Ronny",
    ],
    "los": [
        "Bloß bitte",
        "Groß bitte",
        "Los danke",
        "Lass bitte",
        "Los biete",
        "Bitte los",
        "Los Peter",
        "Los geht's",
        "Los",
        "Bitte",
        "Lauf bitte",
        "Los mit dir",
        "Kloß bitte",
        "Los wieder",
    ],
    "stop_robby": [
        "Stopp Bobby",
        "Stop Robin",
        "Stop Ruby",
        "Stop Robbiechen",
        "Stop Buddy",
        "Stopp Hobby",
        "Top Robby",
        "Stopp Rudi",
        "Stock Robby",
        "Spot Robby",
        "Stopp Robert",
        "Robby stopp",
        "Stop Rocky",
        "Stop",
        "Robby",
        "stop the robot",
    ],
    "stop_bitte": [
        "Stopp biete",
        "Stopp Mitte",
        "Stopp Peter",
        "Top bitte",
        "Stock bitte",
        "Stopp danke",
        "Bitte stopp",
        "Stopp wieder",
        "Stopp bitter",
        "Stopp mit",
        "Stopp",
        "Bitte",
        "Start bitte",
        "Stopp später",
        "Staub bitte",
    ],
    "stop_please": [
        "stop police",
        "stop fleas",
        "shop please",
        "stock please",
        "spot please",
        "please stop",
        "stop now",
        "start please",
        "stop these",
        "stop Lee",
        "stop bleeding",
        "stop",
        "please",
        "top please",
        "step please",
        "stop Belize",
    ],
    "go_please": [
        "go police",
        "go fleas",
        "no please",
        "so please",
        "slow please",
        "please go",
        "go now",
        "go play",
        "go freeze",
        "go peace",
        "go",
        "please",
        "gold please",
        "ghost please",
        "go team",
        "go east",
    ],
}
EN_HARD_ROBBY = [
    "stop Bobby",
    "stop Robin",
    "stop Robert",
    "stop Ruby",
    "stop Rocky",
    "stop Buddy",
    "shop Robbie",
    "Robbie stop",
    "stop Toby",
    "stop",
    "Robbie",
    "spot Robbie",
]
EN_HEY = [
    "hey Bobby",
    "hey hobby",
    "hey Buddy",
    "hey Modi",
    "hey Dodi",
    "hey Ruby",
    "hey Robin",
    "hi Robbie",
    "Robbie hey",
    "hey",
    "hey Rodney",
    "hey Rocky",
]
PREFIX = {
    "de": ["Na, ", "Okay, ", "Und jetzt ", "Also, "],
    "en": ["Okay, ", "Alright, ", "And now, ", "Well, "],
}


def setup_assets():
    for name in ("lessac", "libritts_r"):
        dest = ROOT / "assets/piper" / name
        dest.mkdir(exist_ok=True, parents=True)
        for file in (f"en_US-{name}-medium.onnx", f"en_US-{name}-medium.onnx.json", "MODEL_CARD"):
            path = dest / file
            if path.exists():
                continue
            cached = Path.home() / ".cache/robby-piper" / file
            if file != "MODEL_CARD" and cached.exists():
                path.symlink_to(cached)
                continue
            url = f"https://huggingface.co/rhasspy/piper-voices/resolve/{REV}/en/en_US/{name}/medium/{file}"
            tmp = path.with_suffix(".partial")
            with urllib.request.urlopen(url, timeout=90) as r, tmp.open("wb") as w:
                shutil.copyfileobj(r, w)
            tmp.replace(path)


def partitions():
    pools = {}
    for name, source in [("vctk", "accent")]:
        old = manifest(ROOT / f"corpus/{source}.jsonl")
        pools[name] = {
            s: sorted(
                {
                    r["sid"]
                    for r in old
                    if r["split"] == s and r["model"].startswith(name)
                }
            )
            for s in ("train", "val", "test")
        }
    config = json.loads(
        next((ROOT / "assets/piper/libritts_r").glob("*.onnx.json")).read_text()
    )
    ids = list(range(config["num_speakers"]))
    random.Random(62071).shuffle(ids)
    assert len(ids) >= 25
    pools["libritts_r"] = {"train": ids[:-20], "val": ids[-20:-10], "test": ids[-10:]}
    return pools


def plan():
    rng = random.Random(741256)
    pools = partitions()
    rows = []
    for split, n in [("train", 2250), ("val", 64), ("test", 112)]:
        for i_group, base in enumerate(GROUPS):
            for hard, N in [(False, n), (True, n + int(n * 0.2))]:
                for i in range(N):
                    lang = (
                        "en"
                        if base.endswith("please")
                        or (base in ("hey", "stop_robby") and rng.random() < 0.30)
                        else "de"
                    )
                    synth = rng.random()
                    if split == "train" and synth < 0.12:
                        engine = "espeak"
                        model = "*"
                        speaker = rng.choice(
                            ["en-us", "en-gb", "en-sc", "en-uk-north"]
                            if lang == "en"
                            else ["de", "de+m2", "de+f2", "de+m6"]
                        )
                        sid = 0
                    elif lang == "de" and synth < 0.35:
                        engine = "silero"
                        model = "*"
                        offset = {"train": 1100, "val": 4100, "test": 8100}[split]
                        speaker = "r" + str(
                            offset + rng.randrange(75 if split == "train" else 12)
                        )
                        sid = 0
                    else:
                        engine = "piper"
                        if lang == "en":
                            model = rng.choice(
                                ["vctk", "libritts_r"]
                                if split != "test"
                                else ["vctk", "libritts_r", "lessac"]
                            )
                        else:
                            model = rng.choice(
                                {
                                    "train": [
                                        "thorsten",
                                        "kerstin",
                                        "karlsson",
                                        "vctk_de",
                                    ],
                                    "val": ["pavoque", "vctk_de"],
                                    "test": ["jarvis", "dii", "vctk_de"],
                                }[split]
                            )
                        key = model.replace("vctk_de", "vctk")
                        sid = rng.choice(pools[key][split]) if key in pools else 0
                        speaker = model + ":" + str(sid)
                    if hard:
                        options = (
                            EN_HARD_ROBBY
                            if base == "stop_robby" and lang == "en"
                            else EN_HEY
                            if base == "hey" and lang == "en"
                            else HARD[base]
                        )
                    else:
                        options = (
                            POS[base]
                            if lang != "en" or base not in ("hey", "stop_robby")
                            else (
                                ["Hey Robbie", "Hey, Robby"]
                                if base == "hey"
                                else ["Stop Robbie", "Stop, Robby"]
                            )
                        )
                    phrase = rng.choice(options)
                    if rng.random() < 0.16:
                        prefix = (
                            PREFIX[lang]
                            if split == "train"
                            else (
                                ["Listen, ", "Right, "]
                                if lang == "en"
                                else ["Moment, ", "Na schön, "]
                            )
                        )
                        phrase = rng.choice(prefix) + phrase
                    group = base + ("_conf" if hard else "")
                    uid = f"v3_{split}_{group}_{i:05d}"
                    file = WORK / "audio" / split / group / (uid + ".flac")
                    file.parent.mkdir(exist_ok=True, parents=True)
                    punct = rng.choice(".!?")
                    rows.append(
                        dict(
                            id=uid,
                            split=split,
                            engine=engine,
                            voice=engine + ":" + speaker,
                            model=model,
                            speaker=speaker,
                            sid=sid,
                            lang=lang,
                            phrase=phrase,
                            group=group,
                            file=str(file),
                            end=punct,
                            punct=punct,
                            length=rng.uniform(0.72, 1.30),
                            noise=rng.uniform(0.34, 0.88),
                            noise_w=rng.uniform(0.40, 0.86),
                            pitch=rng.randrange(25, 75),
                            pace=rng.randrange(128, 221),
                            seed=rng.randrange(2**30),
                        )
                    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    setup_assets()
    rows = plan()
    by = defaultdict(list)
    for r in rows:
        by[r["engine"], r["model"]].append(r)
    jobs = []
    for (engine, model), rr in by.items():
        # Large shards amortize loading the synthesizer. Write the manifest only upon success.
        parts = max(1, (len(rr) + 319) // 320)
        jobs.extend((engine, model, rr[k::parts]) for k in range(parts))
    random.Random(880).shuffle(jobs)
    completed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(task, j) for j in jobs]):
            completed += future.result()
            print("rendered", completed, "/", len(rows), flush=True)
    (WORK / "new.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )


if __name__ == "__main__":
    main()
