"""Recheck disagreeing microphone transcripts locally. Never use this on generated PCM."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
import logging
import os
import re
from pathlib import Path
import sys

import numpy as np
from asr_catalog import cache_root
from haru_readout import lexical, matches
from stop_commands import ROBBY_NAMES, is_stop_command

WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haru-hearing")
SPECS = {
    "base": (
        "Systran--faster-whisper-base",
        "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    ),
    "turbo": (
        "deepdml--faster-whisper-large-v3-turbo-ct2",
        "4df90f75321148c3a29a9e2351b7ddf8f5b115a8",
    ),
}


@lru_cache(maxsize=2)
def recognizer(size):
    repo, revision = SPECS[size]
    folder = cache_root() / "hub" / ("models--" + repo) / "snapshots" / revision
    if not (folder / "model.bin").is_file():
        return None
    deps = Path(
        os.environ.get(
            "ROBO_ASR_DEPS", Path(__file__).parent / ".runtime/haru-asr-deps"
        )
    )
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.append(str(deps))
    try:
        from faster_whisper import WhisperModel

        return WhisperModel(
            str(folder),
            device="cpu",
            compute_type="int8",
            cpu_threads=5 if size == "base" else 10,
            local_files_only=True,
        )
    except (ImportError, RuntimeError, OSError) as exc:
        logging.getLogger("haru.live").warning(
            "Optional microphone check %s unavailable (%s)", size, type(exc).__name__
        )
        return None


def decode(size, audio, language=None):
    model = recognizer(size)
    if model is None:
        return None
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=1,
        temperature=0.0,
        without_timestamps=True,
        condition_on_previous_text=False,
        chunk_length=max(2, min(28, round(len(audio) / 16000) + 1)),
    )
    segments = list(segments)
    text = " ".join(s.text.strip() for s in segments).strip()
    clear = bool(segments) and all(
        s.avg_logprob >= -0.75 and s.no_speech_prob < 0.5 for s in segments
    )
    return text, clear, info.language, info.language_probability


def agree(a, b):
    first, second = lexical(a), lexical(b)
    if not first or not second:
        return False
    critical = set(
        "nicht kein keine nein not no never null eins zwei drei vier fünf sechs sieben acht neun zehn".split()
    )
    if [t for t in first if t in critical or t.isdigit()] != [
        t for t in second if t in critical or t.isdigit()
    ]:
        return False
    return SequenceMatcher(a=first, b=second, autojunk=False).ratio() >= 0.65


# In "Alex, wie geht es dir?", Alex is the addressee. A microphone error
# in the same position should never become the human speaker's identity.
ADDRESSED_GREETING = re.compile(
    r"^\s*(?:(?:hey|hi|hallo|moin|servus|hello)\s+)?[^\W\d_]+[,!–—]\s*"
    r"(?P<question>(?:wie geht(?:['’]?s| es)(?: (?:dir|euch))?|how are you)"
    r"(?: (?:heute|so|denn|today|doing)){0,2}[?!., ]*)$",
    re.I,
)


def conversation_words(transcript):
    greeting = ADDRESSED_GREETING.fullmatch(transcript)
    if greeting:
        return greeting["question"]
    return transcript


def resolve(raw, primary):
    audio = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    small = decode("base", audio)
    if not small or agree(primary, small[0]):
        return primary, False
    # Short synthetic or noisy German can be classified as another language.
    # Trust strong English evidence; let the larger multilingual model identify
    # other languages itself. German is the default conversation language.
    lang = small[2] if small[2] in ("de", "en") and small[3] >= 0.8 else None
    if lang is None and not small[1]:
        lang = "de"
    larger = decode("turbo", audio, lang)
    if not larger:
        return primary, False
    if larger[1] and larger[0]:
        return larger[0], False
    if larger[0] and agree(primary, larger[0]):
        return primary, False
    return primary, True


async def check_microphone(raw, primary):
    tokens = lexical(primary)
    if tokens and tokens[-1] in ROBBY_NAMES | {"buddy"}:
        tokens.pop()
    if (
        not primary
        or not 32000 * 0.55 <= len(raw) <= 26 * 32000
        or is_stop_command(" ".join(tokens))
    ):
        return primary, False
    # At most one CPU decode runs, including when a superseded task is cancelled.
    try:
        return await asyncio.get_running_loop().run_in_executor(
            WORKER, resolve, raw, primary
        )
    except (RuntimeError, ValueError, OSError) as exc:
        logging.getLogger("haru.live").warning(
            "Microphone check unavailable (%s)", type(exc).__name__
        )
        return primary, False


async def check_readout(audio, language, script):
    checked = await asyncio.get_running_loop().run_in_executor(
        WORKER, decode, "turbo", audio, language
    )
    return bool(checked and checked[1] and matches(script, checked[0]))
