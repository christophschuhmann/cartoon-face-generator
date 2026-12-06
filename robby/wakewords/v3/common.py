"""Shared paths and command order. No runtime dependency on cloud services."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "v2"), str(ROOT)]
PREVIOUS = Path(os.getenv("WAKE_V2_WORK", Path.home() / ".cache/robby-wake-v2"))
WORK = Path(os.getenv("WAKE_V3_WORK", Path.home() / ".cache/robby-wake-v3"))
WORK.mkdir(parents=True, exist_ok=True)
WORDS = [
    "hey_robby",
    "los_bitte",
    "stop_robby",
    "stop_bitte",
    "stop_please",
    "go_please",
]
GROUPS = ["hey", "los", "stop_robby", "stop_bitte", "stop_please", "go_please"]
LABELS = ["other"] + GROUPS + [g + "_conf" for g in GROUPS]
