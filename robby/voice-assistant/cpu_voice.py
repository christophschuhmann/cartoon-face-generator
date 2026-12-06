"""Sentence synthesis for the CPU deployment while the GPUs are reserved."""
import asyncio
import base64
from functools import lru_cache
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

REVISION = '7d1912925c997866f80a3948d2122926c87a6058'


@lru_cache(maxsize=2)
def voice(english):
    import onnxruntime as ort
    from piper import PiperVoice
    from piper.config import PiperConfig

    root = Path(os.environ.get('ROBO_PIPER_DIR', Path.home() / '.cache/robby-piper'))
    name = 'en_US-lessac-medium' if english else 'de_DE-thorsten-medium'
    path = root / (name + '.onnx')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    return PiperVoice(session, PiperConfig.from_dict(json.loads(path.with_suffix('.onnx.json').read_text())))


def synthesize(text, language):
    speaker = voice(language.lower().startswith('en'))
    chunks = [part.audio_float_array for part in speaker.synthesize(text)]
    if not chunks:
        raise ValueError('Speech synthesis returned no samples')
    rate = speaker.config.sample_rate
    gcd = math.gcd(48000, rate)
    return resample_poly(np.concatenate(chunks), 48000//gcd, rate//gcd).astype('<f4')


def warm():
    synthesize('Bereit.', 'de')
    synthesize('Ready.', 'en')


async def speech_events(text, language):
    yield {'event':'model','model_id':'piper_cpu','checkpoint':{'revision':REVISION}}
    try:
        pcm = await asyncio.to_thread(synthesize, text, language)
    except Exception:
        yield {'event':'speech_unavailable','audio_published':False,'code':'piper_synthesis_failed','attempts':1}
        return
    for offset in range(0, len(pcm), 9600):
        yield {'event':'audio_chunk','sample_rate':48000,'channels':1,
               'pcm_f32':base64.b64encode(pcm[offset:offset+9600].tobytes()).decode('ascii')}
