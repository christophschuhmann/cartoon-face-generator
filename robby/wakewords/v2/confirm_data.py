"""Final confirmation panel. Created after diagnosing masking on the first new panel."""

import json, random
from concurrent.futures import ProcessPoolExecutor
from urllib.request import urlretrieve
from generate import ROOT, WORK, task, phrases

JARVIS = "73dc3f53340f644e9db765e237bc061930779553"


def main():
    directory = ROOT / "assets/piper/jarvis"
    directory.mkdir(parents=True, exist_ok=True)
    for remote, local in [
        ("model.onnx", "model.onnx"),
        ("config.json", "model.onnx.json"),
        ("README.md", "README.md"),
    ]:
        p = directory / local
        if not p.exists():
            urlretrieve(
                "https://huggingface.co/ufozone/piper-de_DE-jarvis-medium/resolve/"
                + JARVIS
                + "/"
                + remote,
                p,
            )
    rng = random.Random(848219)
    rows = []
    for speaker, n in [("jarvis", 300)] + [(f"r{i}", 50) for i in range(950, 970)]:
        kind = "piper" if speaker == "jarvis" else "silero"
        for i in range(n):
            group = ["hey", "los", "hey_conf", "los_conf", "other"][i % 5]
            s = rng.choice(phrases(group, "test"))
            if group == "hey" and i % 3 == 0:
                s = rng.choice(["Hey Robby", "Hej Robbi", "Hey, Robby"])
            uid = f"confirm_{speaker}_{i:04d}"
            dst = WORK / "confirm" / (uid + ".flac")
            dst.parent.mkdir(exist_ok=True, parents=True)
            punct = rng.choice(".!?")
            rows.append(
                dict(
                    id=uid,
                    voice=kind + ":" + speaker,
                    speaker=speaker,
                    engine=kind,
                    split="test",
                    group=group,
                    phrase=s,
                    punct=punct,
                    end=punct,
                    model=speaker,
                    sid=0,
                    file=str(dst),
                    length=rng.uniform(0.80, 1.25),
                    noise=0.68,
                    noise_w=0.65,
                    seed=rng.getrandbits(30),
                )
            )
    jobs = []
    for k in ["piper", "silero"]:
        rr = [r for r in rows if r["engine"] == k]
        jobs.extend((k, "jarvis" if k == "piper" else "*", rr[i::4]) for i in range(4))
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(task, jobs))
    (WORK / "confirm.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    main()
