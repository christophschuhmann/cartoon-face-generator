"""Benchmark true INT8 matrix multiplication and compare both event timelines on validation samples."""

import json, shutil, time
import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType
from generate import HERE, WORK, ROOT
from detect_v2 import Listener
from runtime_check import play_browser
from panels import tasks, wave
import soundfile as sf


def main():
    conf = json.loads((HERE / "config.json").read_text())
    key = conf["checkpoint"]
    dest = WORK / "int8-probe"
    dest.mkdir(exist_ok=True)
    quantize_dynamic(
        WORK / (key + "-float.onnx"),
        dest / "wakewords.onnx",
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    (dest / "config.json").write_text(json.dumps(conf))
    x, sr = sf.read(ROOT / "examples/reference-voices.wav", dtype="float32")
    res = play_browser(dest, HERE / "wakewords.js", x)
    fixture = json.loads((HERE / "runtime.json").read_text())["browser_v2"]
    report = dict(
        checkpoint=key,
        fp32_median_ms=fixture["p50_ms"],
        int8_median_ms=res["p50_ms"],
        int8_p95_ms=res["p95_ms"],
        same_fixture_events=res["events"] == fixture["events"],
        bytes=(dest / "wakewords.onnx").stat().st_size,
    )
    # Quantization of activations needs validation in particular at strict thresholds.
    from features import seed

    rng = np.random.default_rng(10807)
    rows = tasks("val")
    orig = Listener(HERE)
    quant = Listener(dest)
    maxerr = []
    changes = 0
    for ix in rng.choice(len(rows), 120, replace=False):
        y, _ = wave(rows[ix], "val")
        orig.reset()
        quant.reset()
        a = orig.feed(y)
        b = quant.feed(y)
        changes += int([z["events"] for z in a] != [z["events"] for z in b])
        maxerr.extend(
            [
                max(abs(z["scores"][w] - u["scores"][w]) for w in conf["words"])
                for z, u in zip(a, b)
            ]
        )
    report.update(
        validation_trial_timelines_changed=changes,
        validation_trials=120,
        p99_score_abs_error=float(np.quantile(maxerr, 0.99)),
        max_score_abs_error=max(maxerr),
    )
    (HERE / "first-pass/int8-probe.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
