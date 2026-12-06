"""Local acoustic second opinion for short Buddy and Inkling controls."""
from functools import lru_cache
import os
import sys
from pathlib import Path


@lru_cache(maxsize=2)
def _recognizer(path=None):
    deps = os.environ.get('ROBO_ASR_DEPS')
    if deps and deps not in sys.path:
        sys.path.append(deps)
    from faster_whisper import WhisperModel
    return WhisperModel(path or os.environ['ROBO_COMMAND_WHISPER_DIR'], device='cpu',
                        compute_type='int8', cpu_threads=3, local_files_only=True)


# Pinned Systran/faster-whisper-tiny. The existing English Buddy recognizer
# remains available on installations without the multilingual weights.
STOP_REVISION = 'd90ca5fe260221311c53c58e660288d3deb8d356'


def localized_model_dir():
    return Path(os.environ.get('ROBO_STOP_WHISPER_DIR',
        Path.home()/'.cache'/'robby-command-whisper'/STOP_REVISION))


def command_words(samples,*,multilingual=False):
    if multilingual and not (localized_model_dir()/'model.bin').is_file():return []
    model=_recognizer(str(localized_model_dir())) if multilingual else _recognizer()
    segments,_=model.transcribe(samples,language='en',beam_size=2,
        condition_on_previous_text=False,word_timestamps=True,chunk_length=3)
    return [{'word':word.word.strip(),'start':word.start,'end':word.end}
            for segment in segments for word in segment.words]


def recognized_stop(samples):
    """Return a short command only if an independent acoustic decode supports it."""
    import numpy as np
    from stop_commands import is_stop_command
    model_dir=localized_model_dir()
    if (model_dir/'model.bin').is_file():
        model=_recognizer(str(model_dir))
        language='de'
    elif os.environ.get('ROBO_COMMAND_WHISPER_DIR'):
        model=_recognizer()
        language='en'
    else:
        return ''
    audio=np.pad(samples,(1600,3200))
    segments,_=model.transcribe(audio,language=language,beam_size=2,
        condition_on_previous_text=False,chunk_length=3)
    decoded=list(segments)
    if not decoded or any(s.avg_logprob < -1.35 or s.no_speech_prob > .80 for s in decoded):
        return ''
    transcript=' '.join(s.text.strip() for s in decoded)
    return transcript if is_stop_command(transcript) else ''
