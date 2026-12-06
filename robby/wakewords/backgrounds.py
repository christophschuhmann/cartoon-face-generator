"""Public environmental sounds and German read speech; official splits kept separate."""
import csv, io, json, math, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from prepare import ROOT
BASE=ROOT/'corpus/background'
ESC='https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/'
FLEURS='https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/de_de/'
def urlbytes(url):
    for k in range(4):
        try:
            with urlopen(url,timeout=90) as r:return r.read()
        except OSError:
            if k==3:raise
            time.sleep(k+1)
def save(row,blob):
    dest=ROOT/row['file'];dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        x,sr=sf.read(io.BytesIO(blob),dtype='float32')
        if x.ndim==2:x=x.mean(axis=1)
        if sr!=16000:
            g=math.gcd(sr,16000);x=resample_poly(x,16000//g,sr//g)
        tmp=dest.with_suffix('.partial');sf.write(tmp,x,16000,format='FLAC');tmp.replace(dest)
    row['duration']=sf.info(dest).duration;return row
def write(rows,name):
    f=BASE/(name+'.jsonl');tmp=f.with_suffix('.partial')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));tmp.replace(f)
def esc():
    meta=list(csv.DictReader(io.StringIO(urlbytes(ESC+'meta/esc50.csv').decode())))
    def fetch(r):
        file=r['filename'];split={'4':'val','5':'test'}.get(r['fold'],'train')
        row=dict(id='esc-'+file[:-4],engine='esc50',category=r['category'],group='ambient',split=split,file=f'corpus/background/esc/{file[:-4]}.flac')
        return save(row,b'' if (ROOT/row['file']).exists() else urlbytes(ESC+'audio/'+file))
    selected=[]
    for group in sorted({(m['fold'],m['category']) for m in meta}):
        selected += [m for m in meta if (m['fold'],m['category'])==group][:4]
    with ThreadPoolExecutor(12) as pool:rows=list(pool.map(fetch,selected))
    write(rows,'esc');print('ESC',len(rows),flush=True)
def fleurs(pair):
    remote,split,limit=pair
    meta={r[1]:r[2] for r in csv.reader(io.StringIO(urlbytes(FLEURS+remote+'.tsv').decode()),delimiter='\t') if len(r)>=3}
    rows=[]
    with urlopen(FLEURS+'audio/'+remote+'.tar.gz',timeout=120) as raw,tarfile.open(fileobj=raw,mode='r|gz') as archive:
        for member in archive:
            name=Path(member.name).name
            if not member.isfile() or name not in meta:continue
            sentence=meta[name]
            if any(w in sentence.casefold() for w in ('robby','robbie','robbi','los bitte','los, bitte')):continue
            row=dict(id='fleurs-'+name[:-4],engine='fleurs',category='German read speech',group='ordinary',split=split,phrase=sentence,file=f'corpus/background/de_{split}/{name[:-4]}.flac')
            rows.append(save(row,archive.extractfile(member).read()))
            if len(rows)>=limit:break
    if len(rows)<limit:raise RuntimeError('Incomplete FLEURS subset')
    write(rows,'fleurs_'+split);print('FLEURS',split,len(rows),flush=True)
if __name__=='__main__':
    BASE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        tasks=[pool.submit(esc)]+[pool.submit(fleurs,spec) for spec in [('train','train',260),('dev','val',180),('test','test',550)]]
        for task in tasks:task.result()
