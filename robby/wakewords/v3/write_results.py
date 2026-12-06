"""Write the public comparison from the frozen streaming scores and replay measurements."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {
    "hey_robby": "Hey Robby",
    "los_bitte": "Los bitte",
    "stop_robby": "Stop Robby",
    "stop_bitte": "Stop bitte",
    "stop_please": "Stop please",
    "go_please": "Go please",
}


def load(name):
    return json.loads((HERE / name).read_text())


def rate(pair):
    a, b = pair
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "—"


def main():
    report = load("results-test.json")
    reg = load("results-regression.json")
    fresh = load("results-fresh.json")
    initial = load("first-pass/results-test.json")
    cfg = load("config.json")
    rt = load("runtime.json")
    mined = load("mining.json")
    bg = report["v3"]["hey_robby"]["background_hours"]
    lines = [
        "# How well does Robby hear six commands?",
        "",
        f"The released checkpoint is **{cfg['checkpoint']}**. One {(cfg['bytes'] / 1048576):.2f} MiB ONNX model produces all six scores every 160 ms on the device. Its four Whisper-tiny encoder blocks share the same audio features."
        if cfg["checkpoint"].startswith("d4")
        else f"The released two-block checkpoint is **{cfg['checkpoint']}**, with a {cfg['bytes'] / 1048576:.2f} MiB graph.",
        "",
        "## Detection on held-out voices",
        "",
        "Each source take is replayed clean, with a background mixture, and with competing speech plus environmental sound. A hit means the first event for that class occurred from 240 ms before to 1,000 ms after the estimated end of the phrase. The rightmost column measures this delay on successful detections. All target phrases in this panel are synthesized. The three views reuse each take.",
        "",
        "| Phrase | Clean | Mixed | Crowded | Median trigger after phrase end |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, m in report["v3"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    NAMES[k],
                    *(rate(m["views"][v]) for v in ("clean", "mixed", "crowded")),
                    f"{m['median_delay_ms']} ms",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Accidental triggers",
            "",
            f"Each detector heard the same {bg:.2f} hours of continuous held-out German and English speech and environmental recordings. Each full background clip was streamed in recorded order. The listener reset between clips. The count is per detector. The other columns count trials with at least one unexpected trigger. The genuine one-word recordings contain “go”, “stop”, “yes” or “no”.",
            "",
            "| Phrase | Its own sound-alikes | Other valid commands | Human one-word clips, replayed in three conditions | Continuous background alarms |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, m in report["v3"].items():
        cross = list(m["other_command_triggers"].values())
        lines.append(
            "| "
            + " | ".join(
                [
                    NAMES[k],
                    rate(m["false_hard"]),
                    rate(tuple(map(sum, zip(*cross)))),
                    rate(m["human_single_word_negatives"]),
                    str(m["background_alarms"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Paired comparison with the previous release",
            "",
            "Both releases use their published thresholds on exactly the same waveforms in each column. The six-command test includes new pronunciations. The second panel replays the prior 21 voice settings and older confusables. Rates pool the three acoustic conditions. A missed send requires a retry; an accidental send can submit a request, so both measures matter.",
            "",
            "| Panel | Phrase | v2 recall | v3 recall | v2 sound-alike triggers | v3 sound-alike triggers |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for label, rr in [("New", report), ("Previous confirmation", reg)]:
        for k in ("hey_robby", "los_bitte"):
            a, b = rr["v2"][k], rr["v3"][k]
            lines.append(
                "| "
                + " | ".join(
                    [
                        label,
                        NAMES[k],
                        rate((a["correct"], a["targets"])),
                        rate((b["correct"], b["targets"])),
                        rate(a["false_hard"]),
                        rate(b["false_hard"]),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Fresh pronunciation check",
            "",
            "After the first browser trial we added a comparison of averaged checkpoints and short rolling mean scores. Two additional English Piper voices (Amy and Alba) and 16 new German Silero voice seeds were reserved for this final check. Neither the checkpoint nor the thresholds were chosen using these clips. German Silero settings share a synthesizer. Genuine voice recordings remain important.",
            "",
            "| Phrase | Clean | Mixed | Crowded | Sound-alike triggers |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, m in fresh["v3"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    NAMES[k],
                    *(rate(m["views"][v]) for v in ("clean", "mixed", "crowded")),
                    rate(m["false_hard"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## First pass and refinement",
            "",
            "The initial six-checkpoint experiment used consecutive score crossings. Two of six phrases in the fixed continuous smoke clip were missed. The refinement considers temporally averaged evidence, two averaged-weight candidate models and a higher validation sound-alike allowance for stop actions. The original held-out panel was already examined at that point. The fresh panel above was evaluated after the new thresholds and checkpoint were frozen.",
            "",
            "| Phrase | Initial recall on original test | Released recall on same test |",
            "|---|---:|---:|",
        ]
    )
    for k, m in initial["v3"].items():
        b = report["v3"][k]
        lines.append(
            f"| {NAMES[k]} | {rate((m['correct'], m['targets']))} | {rate((b['correct'], b['targets']))} |"
        )
    lines.extend(
        [
            "",
            "## Selection and runtime checks",
            "",
            f"We admitted 69,080 unique training takes. The eight candidates include two averaged checkpoints, two encoder depths and a further four-block fine-tune that oversampled {sum(v['selected'] for v in mined.values()):,} difficult training takes. The final checkpoint and thresholds were selected by validation utility. The browser uses one encoder pass per hop. [Data counts](inventory.json) · [Validation selection](validation.json) · [Training recipe](README.md)",
            "",
            f"On a fixed six-command waveform, Chromium/WASM and Python ONNX Runtime agreed on {len(rt['native'])} emitted events. The largest absolute ONNX versus PyTorch score difference over 60 additional non-silent checks was {rt['max_abs_error']:.6g}. The browser replay timing applies to the test host. [Replay data and timing](runtime.json)",
            "",
            "The intended positive phrases still need independent recordings from humans using phone microphones. Synthetic recall, and even a short run with zero background alarms, leave uncertainty about day-long use with nearby conversation, television or music. [Full test counts and ASR-confirmed subset](results-test.json) · [Prior confirmation panel](results-regression.json)",
        ]
    )
    if (HERE / "hosted-browser.json").exists():
        lines.extend(
            [
                "",
                "## Hosted web checks",
                "",
                "In Chromium with an injected microphone, each of the three stop phrases discarded a recording before any audio upload. Both send phrases produced reply audio through Inkling. “Stop Robby” interrupted a playing reply. A trial at the first audio packet missed the stop; a separate repeat succeeded and the playback queue stayed empty 900 ms later. The older German arithmetic fixture received the answer four. [Hosted test record](hosted-browser.json)",
            ]
        )
    if (HERE / "phase-check.json").exists():
        phase = load("phase-check.json")
        text = ", ".join(
            f"{name} {sum(row['hits'][key] for row in phase)}/{len(phase)}"
            for key, name in NAMES.items()
        )
        lines.extend(
            [
                "",
                "We also shifted the fixed smoke recording across eight possible 20 ms microphone-block offsets within the 160 ms inference hop. Timely correct events by phrase were "
                + text
                + ". [Offset replay](phase-check.json)",
            ]
        )
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
