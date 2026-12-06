"""Independent ASR audit of all new held-out positives; exclude no samples from primary metrics."""

import json, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
from os import environ

HERE = Path(__file__).resolve().parent
WORK = Path(environ.get("WAKE_V2_WORK", str(Path.home() / ".cache/robby-wake-v2")))


def manifest(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


REV = "2bf128600aac4b16946f7ed8372e56117fe5e23b"


def canonical(s):
    aliases = {k: "robby" for k in ["robbie", "robbi", "robi", "roby", "robby"]} | {
        k: "hey" for k in ["he", "heh", "hei", "hej", "hi", "hey"]
    }
    return [aliases.get(k, k) for k in re.findall(r"\w+", s.casefold())]


def process(rows):
    import torch, moondream

    torch.set_num_threads(2)
    root = (
        Path.home()
        / ".cache/robby-photon/models/models--moondream--parakeet-redux/snapshots"
        / REV
    )
    model = moondream.photon(
        "moondream/parakeet-redux",
        model_path=str(root),
        device="cpu",
        cpu_threads=2,
        single_pass_batch_capacity=1,
        decode_path="native",
    )
    out = []
    try:
        for r in rows:
            x, sr = sf.read(r["file"], dtype="float32")
            z = model.transcribe(
                audio=np.pad(x, (3200, 4800)), sample_rate=sr, timestamps="word"
            )["text"]
            want = ["hey", "robby"] if r["group"] == "hey" else ["los", "bitte"]
            out.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    expected=r["phrase"],
                    asr=z,
                    confirmed=canonical(z)[-2:] == want,
                )
            )
    finally:
        model.close()
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    confirmation = parser.parse_args().confirmation
    rr = [
        r
        for r in manifest(WORK / ("confirm.jsonl" if confirmation else "new.jsonl"))
        if r["split"] == "test" and r["group"] in ("hey", "los")
    ]
    with ProcessPoolExecutor(3) as pool:
        out = [
            r
            for chunk in pool.map(process, [rr[i::3] for i in range(3)])
            for r in chunk
        ]
    (HERE / ("confirm-asr.jsonl" if confirmation else "test-asr.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    )
    print(sum(r["confirmed"] for r in out), "/", len(rr))
