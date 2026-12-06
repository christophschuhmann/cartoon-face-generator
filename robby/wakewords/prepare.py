"""Install German Piper checkpoints and their model cards for this experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json, hashlib, shutil, time
ROOT = Path(__file__).resolve().parent
REV = "a6a610ca99eea18a5730d7db5b46ad129b80d5ac"
VOICES = dict(mls="medium", kerstin="medium", thorsten="medium", karlsson="low", ramona="low", pavoque="low", eva_k="x_low")
def download(voice):
    quality=VOICES[voice]
    base=f"https://huggingface.co/rhasspy/piper-voices/resolve/{REV}/de/de_DE/{voice}/{quality}/"
    root=ROOT/"assets/piper"/voice
    root.mkdir(exist_ok=True,parents=True)
    name=f"de_DE-{voice}-{quality}.onnx"
    for filename in (name+'.json',name,'MODEL_CARD'):
        dest=root/filename
        if not dest.exists():
            temp=dest.with_suffix(dest.suffix+'.part')
            for attempt in range(3):
                try:
                    with urlopen(base+filename,timeout=100) as src,temp.open('wb') as out:shutil.copyfileobj(src,out)
                    temp.replace(dest);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(attempt+1)
    cfg=json.loads((root/(name+'.json')).read_text())
    print(voice,cfg['num_speakers'],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:list(pool.map(download,VOICES))
