"""One fixed voice reference for Haru and the Humaneness readout."""

import hashlib
import os
from pathlib import Path

SMALL_ROOT = Path(
    os.environ.get(
        "ROBBY_HUMANENESS_SMALL",
        Path(__file__).resolve().parent.parent / "humaneness-small",
    )
)
MIRA_SHA = "386efe3db9e1acb657732802ed385bf8e9f1aaa0a2ec71f861a210c58e5290ab"


def mira_reference():
    path = Path(
        os.environ.get(
            "ROBBY_HARU_REFERENCE",
            SMALL_ROOT / "fixed-references/audio/emolia_c1699.wav",
        )
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != MIRA_SHA:
        raise ValueError(
            "The fixed Mira reference does not match its published checksum"
        )
    return path
