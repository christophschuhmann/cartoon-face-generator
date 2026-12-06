"""Export the frozen model, check non-silent held-out scores and verify Chromium/WASM event parity."""

import hashlib
import json
import zipfile
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from common import HERE, ROOT, WORK, LABELS, GROUPS, WORDS
from evaluate_six import save
from export import pack_weights
from network import KeywordNet, PCMModel, Spectrum
from detect_v2 import Listener
from runtime_check import play_browser
from features import manifest, read, trim
from fixture import build


def export_model():
    c = json.loads((HERE / "config.json").read_text())
    key = c["checkpoint"]
    torch.set_num_threads(2)
    model = KeywordNet(int(key[1]), classes=len(LABELS)).eval()
    model.load_state_dict(
        torch.load(WORK / (key + ".pt"), weights_only=True, map_location="cpu")
    )
    model.half().float()
    wrapper = PCMModel(model, command_count=len(WORDS)).eval()
    tmp = WORK / (key + "-float.onnx")
    torch.onnx.export(
        wrapper,
        torch.zeros(1, 32000),
        str(tmp),
        opset_version=17,
        dynamo=False,
        input_names=["pcm"],
        output_names=["scores"],
    )
    dst = HERE / "wakewords.onnx"
    pack_weights(tmp, dst)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(dst), opt, providers=["CPUExecutionProvider"])
    rows = [r for r in manifest(WORK / "held.jsonl") if r["split"] == "test"]
    rng = np.random.default_rng(8152)
    maxerr = 0.0
    for group in GROUPS:
        group_rows = [r for r in rows if r["group"] == group]
        for idx in rng.choice(len(group_rows), 10, replace=False):
            x = trim(read(group_rows[idx]))
            x = x[-28000:]
            pcm = np.pad(x, (32000 - len(x) - 3200, 3200))[None].astype("f")
            score = sess.run(None, {"pcm": pcm})[0]
            with torch.no_grad():
                target = (
                    model(Spectrum()(torch.from_numpy(pcm))).softmax(-1)[:, 1:7].numpy()
                )
            maxerr = max(maxerr, float(abs(target - score).max()))
    assert maxerr < 0.005, maxerr
    c.update(
        bytes=dst.stat().st_size,
        sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        export_max_abs_error=maxerr,
    )
    save(HERE / "config.json", c)
    return maxerr


def main():
    maxerr = export_model()
    path = HERE / "six-commands.wav"
    build()
    x, _ = sf.read(path, dtype="float32")
    listener = Listener(HERE)
    native = [
        {"seconds": r["seconds"], "word": w}
        for r in listener.feed(x)
        for w in r["events"]
    ]
    web = play_browser(HERE, HERE / "wakewords.js", x)
    assert "error" not in web and native == web["events"], (native, web)
    assert [r["word"] for r in native] == WORDS, native
    save(
        HERE / "runtime.json",
        dict(native=native, chromium=web, onnx_checks=60, max_abs_error=maxerr),
    )
    from write_results import main as write_results

    write_results()
    bundle = build_bundle()
    print(
        "ONNX/browser parity",
        maxerr,
        "events",
        native,
        "size",
        bundle.stat().st_size,
        flush=True,
    )


def build_bundle():
    bundle = HERE / "robby-six-wakewords.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [
            "config.json",
            "wakewords.onnx",
            "wakewords.js",
            "six-commands.wav",
            "six-commands.json",
            "runtime.json",
            "environment.json",
            "results-test.json",
            "README.md",
            "RESULTS.md",
            "inventory.json",
            "results-regression.json",
            "results-fresh.json",
            "validation.json",
        ]:
            z.write(HERE / name, name)
        for name in ("phase-check.json", "hosted-browser.json"):
            if (HERE / name).exists():
                z.write(HERE / name, name)
        z.write(ROOT / "v2/detect_v2.py", "detect.py")
        z.write(ROOT / "notices/whisper-LICENSE.txt", "notices/whisper-LICENSE.txt")
        z.write(ROOT / "notices/SOURCES.txt", "notices/SOURCES.txt")
        for name in ("thorsten", "vctk"):
            z.write(
                ROOT / "assets/piper" / name / "MODEL_CARD",
                f"notices/{name}-MODEL_CARD",
            )
    return bundle


if __name__ == "__main__":
    main()
