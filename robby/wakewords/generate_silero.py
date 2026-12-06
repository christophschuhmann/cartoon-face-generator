"""Third German TTS engine. Keep named speakers disjoint from all Piper splits."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io,json,random,hashlib
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from generate_piper import PHRASES,ROOT
from generate_context import TRAIN,HOLD
URL='https://models.silero.ai/models/tts/de/v3_de.pt'
CHECKSUM='2e22f38619e1d1da96d963bda5fab6d53843e8837438cb5a45dc376882b0354b'
CK=ROOT/'assets/silero/v3_de.pt'
def render(rows):
    import torch
    torch.set_num_threads(1);m=torch.package.PackageImporter(str(CK)).load_pickle('tts_models','model')
    for r in rows:
        dst=ROOT/r['file'];dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.exists():continue
        speaker=r['speaker'];seed=int(r['seed'])
        # Restore the same pseudo-speaker sampling seed for each rendering by
        # this speaker. Named voices come from the original German checkpoint.
        torch.manual_seed(61100+int(speaker[1:]) if speaker.startswith('r') else seed)
        with torch.inference_mode(),redirect_stdout(io.StringIO()):
            x=m.apply_tts(text=r['phrase']+r['punct'],speaker='random' if speaker.startswith('r') else speaker,sample_rate=24000)
        tmp=dst.with_suffix('.partial');sf.write(tmp,resample_poly(x.numpy(),2,3),16000,format='FLAC');tmp.replace(dst)
def main():
    CK.parent.mkdir(exist_ok=True,parents=True)
    if not CK.exists():urlretrieve(URL,CK)
    if hashlib.sha256(CK.read_bytes()).hexdigest()!=CHECKSUM:raise RuntimeError('Unexpected Silero artifact')
    rows=[];rng=random.Random(9217)
    for split,speakers in [('train',['bernd_ungerer']+[f'r{i}' for i in range(24)]),('val',['friedrich']),('test',['hokuspokus'])]:
        for speaker in speakers:
            n=(50 if speaker.startswith('r') else 240) if split=='train' else 320
            for i in range(n):
                group=('hey','los','hey_conf','los_conf','hey_conf','los_conf','other','hey','los','other')[i%10]
                phrases=PHRASES[group]
                if group!='other' and i%3==0:phrases=(TRAIN if split=='train' else HOLD)[group]
                uid=f'silero_{speaker}_{i:04d}'
                rows.append(dict(id=uid,voice='silero:'+speaker,speaker=speaker,group=group,phrase=rng.choice(phrases),punct=rng.choice('.!?'),
                    engine='silero-de',split=split,seed=rng.getrandbits(30),file=f'corpus/silero/{uid}.flac'))
    (ROOT/'corpus/silero.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    with ProcessPoolExecutor(8) as pool:list(pool.map(render,[rows[i::8] for i in range(8)]))
    print(len(rows),flush=True)
if __name__=='__main__':main()
