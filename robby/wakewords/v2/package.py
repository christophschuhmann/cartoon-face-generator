"""Publish an offline inference kit and an inspectable benchmark summary."""

import json, hashlib, zipfile
from generate import HERE, ROOT


def js(p):
    return json.loads((HERE / p).read_text())


def frac(z):
    x, n = z
    return f"{100 * x / n:.1f}% ({x:,}/{n:,})" if n else "—"


def lines_for(panel):
    res = js(f"results-{panel}.json")
    lines = []
    for w in ["hey_robby", "los_bitte"]:
        a, b = [res[k][w] for k in ["v1", "v2"]]
        for label, f in [
            ("All target trials", "positive"),
            ("ASR-confirmed subset", "asr_confirmed_positive"),
            ("Confusable phrases firing", "hard"),
            ("Other negative trials firing", "other"),
        ]:
            if f in a:
                lines.append(f"| {w} | {label} | {frac(a[f])} | {frac(b[f])} |")
        for view in a["by_view"]:
            lines.append(
                f"| {w} | {view} recall | {frac(a['by_view'][view])} | {frac(b['by_view'][view])} |"
            )
        if a["background"][1]:
            lines.append(
                f"| {w} | Background alarms in {a['background'][1]:.3f} hours | {a['background'][0]} | {b['background'][0]} |"
            )
        lines.append(
            f"| {w} | Median time from phrase end to first correct trigger | {a['median_delay_ms']} ms | {b['median_delay_ms']} ms |"
        )
    return lines


def main():
    conf = js("config.json")
    inv = js("inventory.json")
    v = js("validation.json")
    rt = js("runtime.json")
    train = js(conf["checkpoint"] + ".json")
    heads = [
        "# Results for the retrained German wakewords",
        "",
        f"The new release uses {conf['checkpoint']} with {train['parameters']:,} trainable parameters ({conf['bytes'] / 1048576:.2f} MiB in the exported ONNX). It handles both commands in one pass.",
        "",
        f"We generated {inv['new_takes']:,} extra training takes, plus {inv['new_by_split']['val']:,} validation and {inv['new_by_split']['test']:,} test takes. After fingerprint checks, {inv['all_unique_training_files']:,} unique training files qualified, including {inv['unique_admitted']['new']:,} additions. Each architecture saw 398,400 augmented presentations through the final stress training stage, sampled with replacement. An additional 1,300 takes were reserved for the confirmation test.",
        "",
        "## Validation selection",
        "",
        "| Checkpoint | Hey Robby recall | Los bitte recall |",
        "|---|---:|---:|",
    ]
    for k, c in v["candidates"].items():
        heads.append(
            f"| {k} | {100 * c['hey_robby']['validation_recall']:.1f}% | {100 * c['los_bitte']['validation_recall']:.1f}% |"
        )
    for p, title in [
        ("confirm", "Final confirmation on 21 untouched voice settings"),
        ("new", "First stress panel, revisited after diagnosing masking"),
        ("legacy", "Previously published regression panels"),
    ]:
        heads.extend(
            [
                "",
                f"## {title}",
                "",
                "| Command | Measure | Previous full | Retrained |",
                "|---|---|---:|---:|",
                *lines_for(p),
            ]
        )
    heads.extend(
        [
            "",
            "## On-device cost",
            "",
            "| Desktop, 160 ms audio hops | Median compute | 95th percentile |",
            "|---|---:|---:|",
            f"| Previous full, single-thread Chromium/WASM | {rt['browser_v1']['p50_ms']:.1f} ms | {rt['browser_v1']['p95_ms']:.1f} ms |",
            f"| Retrained, single-thread Chromium/WASM | {rt['browser_v2']['p50_ms']:.1f} ms | {rt['browser_v2']['p95_ms']:.1f} ms |",
            f"| Retrained, native ONNX CPU, two threads | {rt['cpu_p50_ms']:.1f} ms | {rt['cpu_p95_ms']:.1f} ms |",
            "",
            "The browser replay and Python runner emitted the same events at the same sample positions. Device times come from the desktop training workstation. Mobile latency and live microphone recall still require a device trial.",
            "",
            "Positive speech is synthesized. The real negative recordings contain spoken German and environmental sounds. Clip-level percentages count multiple acoustic views of the same take; see the JSON results for per-engine counts and voice-cluster uncertainty estimates.",
            "",
        ]
    )
    other = js("alternate/config.json")
    confirm = js("results-confirm.json")
    alt = js("alternate/results-confirm.json")
    heads.extend(
        [
            "## Accuracy and inference cost of both sizes",
            "",
            "| Profile | Confirmation recall, Hey Robby | Confirmation recall, Los bitte | Browser median | ONNX payload |",
            "|---|---:|---:|---:|---:|",
            f"| Previous full | {frac(confirm['v1']['hey_robby']['positive'])} | {frac(confirm['v1']['los_bitte']['positive'])} | {rt['browser_v1']['p50_ms']:.1f} ms | Multiple files |",
            f"| {conf['checkpoint']} | {frac(confirm['v2']['hey_robby']['positive'])} | {frac(confirm['v2']['los_bitte']['positive'])} | {rt['browser_v2']['p50_ms']:.1f} ms | {conf['bytes'] / 1048576:.2f} MiB |",
            f"| {other['checkpoint']} | {frac(alt['v2']['hey_robby']['positive'])} | {frac(alt['v2']['los_bitte']['positive'])} | {rt['browser_alternate']['p50_ms']:.1f} ms | {other['bytes'] / 1048576:.2f} MiB |",
            "",
            "## Selected confusables in the published regression panel",
            "",
            "| Utterance | Previous triggers / trials | Retrained triggers / trials |",
            "|---|---:|---:|",
        ]
    )
    legacy = js("results-legacy.json")
    for w, words in [
        ("hey_robby", ["hey body", "hey modi", "hey dodi", "hey buddy"]),
        ("los_bitte", ["los danke", "bitte los", "bloß bitte"]),
    ]:
        for word in words:
            if word in legacy["v1"][w]["confusables"]:
                before = legacy["v1"][w]["confusables"][word]
                after = legacy["v2"][w]["confusables"][word]
                heads.append(
                    f"| {word} | {before[0]} / {before[1]} | {after[0]} / {after[1]} |"
                )
    heads.extend(
        [
            "",
            "The confirmation panel is the independent endpoint. The original published panels and first masking panel are regression tests. All reported score thresholds were frozen on validation before the confirmation scores were examined.",
            "",
        ]
    )
    (HERE / "RESULTS.md").write_text("\n".join(heads))
    out = ROOT / "robby-wakewords-de-v2.zip"
    with zipfile.ZipFile(
        out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for name in [
            "config.json",
            "wakewords.onnx",
            "wakewords.js",
            "detect_v2.py",
            "README.md",
            "RESULTS.md",
            "results-legacy.json",
            "results-new.json",
            "results-confirm.json",
            "validation.json",
            "environment.json",
            "runtime.json",
            "inventory.json",
            "score-parity.json",
        ]:
            z.write(HERE / name, name)
        z.write(ROOT / "notices/whisper-LICENSE.txt", "notices/whisper-LICENSE.txt")
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("wakewords.onnx")).hexdigest() == conf["sha256"]
    alt = HERE / "alternate"
    title = js("alternate/config.json")["checkpoint"]
    alternate_zip = ROOT / "robby-wakewords-de-v2-alternate.zip"
    with zipfile.ZipFile(
        alternate_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for name in [
            "config.json",
            "wakewords.onnx",
            "results-legacy.json",
            "results-new.json",
            "results-confirm.json",
        ]:
            z.write(alt / name, name)
        for name in [
            "detect_v2.py",
            "wakewords.js",
            "environment.json",
            "validation.json",
            "README.md",
        ]:
            z.write(HERE / name, name)
        z.writestr(
            "PROFILE.txt",
            f"Alternate model size. Checkpoint {title}. See config.json and results-new.json for this model's own operating point and metrics.",
        )
        z.write(ROOT / "notices/whisper-LICENSE.txt", "notices/whisper-LICENSE.txt")
    with zipfile.ZipFile(alternate_zip) as z:
        assert z.testzip() is None
        assert (
            hashlib.sha256(z.read("wakewords.onnx")).hexdigest()
            == js("alternate/config.json")["sha256"]
        )
    print(out, out.stat().st_size, alternate_zip, alternate_zip.stat().st_size)


if __name__ == "__main__":
    main()
