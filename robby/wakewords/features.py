"""Prepare acoustic training windows and independent streaming validation/test cases."""
import argparse, json,random,hashlib,time,os
from pathlib import Path
from functools import lru_cache
import numpy as np
import soundfile as sf
from scipy.signal import lfilter,fftconvolve
from frontend import Frontend,ROOT

RATE=16000
def manifest(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'little')
def read(row):
    x,sr=sf.read(ROOT/row['file'],dtype='float32');assert sr==RATE
    return x
def trim(x):
    rms=np.sqrt((x[:len(x)//160*160].reshape(-1,160)**2).mean(axis=1))
    if not len(rms):return x
    hit=np.flatnonzero(rms>max(.001,rms.max()*.024))
    return x[max(0,(hit[0]-3)*160):min(len(x),(hit[-1]+4)*160)] if len(hit) else x
def rms(x):
    return max(.00001,float(np.sqrt(np.mean(np.square(x)))))
class Mixer:
    def __init__(self,bg):
        self.by={k:[r for r in bg if r['engine']==k] for k in ('esc50','fleurs')}
    @lru_cache(maxsize=48)
    def load(self,file):
        return read({'file':file})
    def bed(self,n,rng):
        rows=self.by['esc50' if rng.random()<.54 else 'fleurs'];r=rows[rng.integers(len(rows))]
        a=self.load(r['file'])
        if len(a)<n:a=np.tile(a,1+n//len(a))
        start=rng.integers(len(a)-n+1);return a[start:start+n].copy()
    def scene(self,row,view,evaluation):
        rng=np.random.default_rng(seed(row['id'],view,evaluation))
        x=trim(read(row))
        # Training contains quiet/loud deliveries, variable pace and short room reflections.
        if not evaluation:
            speed=2**rng.uniform(-.27,.27);x=np.interp(np.arange(0,len(x),speed),np.arange(len(x)),x).astype('f')
        if not evaluation or view=='mixed':
            if rng.random()<.42:
                h=np.zeros(rng.integers(420,2100),'f');h[0]=1
                for _ in range(7):
                    k=rng.integers(80,len(h));h[k]+=rng.uniform(-.28,.32)*np.exp(-k/1500)
                x=fftconvolve(x,h).astype('f')
            if rng.random()<.3:x=lfilter([rng.uniform(.26,.64)],[1,-.60],x).astype('f')
        n=5*RATE if evaluation else RATE*2
        if evaluation:
            # At least 1.6 s of preceding context. Leave time for two positive decisions after the phrase.
            offset=int(rng.uniform(1.62,1.78)*RATE)
        else:
            offset=n-len(x)-int(rng.uniform(-.04,.78)*RATE)
        gain=rng.uniform(.033,.15)/rms(x)
        speech=np.zeros(n,'f');start=max(offset,0);sx=max(-offset,0);keep=min(n-start,len(x)-sx)
        if keep>0:speech[start:start+keep]=x[sx:sx+keep]*gain
        if ((evaluation and view=='mixed') or (not evaluation and rng.random()<.73)):
            bed=self.bed(n,rng);snr=rng.uniform(5,15) if evaluation else rng.uniform(2,26)
            bed*=rms(x)*gain*10**(-snr/20)/rms(bed);speech+=bed
        if not evaluation and rng.random()<.2:speech+=rng.normal(0,rng.uniform(.001,.013),n).astype('f')
        speech/=max(1,float(np.max(np.abs(speech)))/.97)
        return speech,(offset+len(x))/RATE
def extract(split,source,device):
    feat=ROOT/os.getenv('WAKE_FEATURES_DIR','features');feat.mkdir(exist_ok=True)
    bg=[r for f in sorted((ROOT/'corpus/background').glob('*.jsonl')) for r in manifest(f) if r['split']==split]
    engine=Frontend(device,offline_batch=True,scale=float(os.getenv("WAKE_PCM_SCALE","1")));mix=Mixer(bg);t0=time.monotonic()
    if source in ('background','freshbg'):
        rows=bg if source=='background' else manifest(ROOT/'corpus/freshbg.jsonl');out=[];meta=[]
        for r in rows:
            x=read(r)
            if split=='train':
                rng=np.random.default_rng(seed(r['id'],'bg'));candidates=[]
                for _ in range(6):
                    a=rng.integers(max(1,len(x)-32000+1));y=x[a:a+32000]
                    candidates.append(np.pad(y,(0,32000-len(y)))*rng.uniform(.35,1.3))
                out.extend(engine(candidates));meta.extend([{**r,'view':'negative'}]*len(candidates))
            else:
                # A continuous recording with a fresh listener per file, including its initial/final partial history.
                seq=engine.sequence(x[None,:])[0]
                out.append(seq);meta.append({**r,'sequence':len(seq),'seconds':len(x)/RATE})
        if split=='train':out=np.stack(out)
        else:out=np.concatenate(out)
    else:
        rows=[r for r in manifest(ROOT/f'corpus/{source}.jsonl') if r['split']==split]
        if source in ('hv','hvextra','accent','silero'):
            ok={r['id'] for r in manifest(ROOT/f'reports/{source}-asr.jsonl') if r['accepted']}
            rows=[r for r in rows if r['id'] in ok]
        eval_mode=split!='train';variants=('clean','mixed') if eval_mode else range(4 if source in ('hv','hvextra') else 2)
        tasks=[(r,k) for r in rows for k in variants];random.Random(826).shuffle(tasks)
        out=[];meta=[]
        for at in range(0,len(tasks),16):
            waves=[]
            for row,view in tasks[at:at+16]:
                y,end=mix.scene(row,view,eval_mode);waves.append(y)
                meta.append({**row,'view':view,'end':end})
            if waves:out.append((engine.sequence(waves) if eval_mode else engine(waves)).astype('float16'))
        if not out:raise ValueError(f'No eligible {source} {split} data')
        out=np.concatenate(out)
    stem=feat/f'{split}-{source}'
    np.save(str(stem)+'.npy',np.asarray(out,dtype='float16'))
    Path(str(stem)+'.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in meta))
    print(split,source,len(meta),out.shape,round(time.monotonic()-t0,1),'s',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source',choices=['native','hv','accent','context','hvextra','silero','background','fresh','mms','freshbg','phonetic']);a.add_argument('--split',nargs='+',default=['train','val','test']);a.add_argument('--device',default='1');args=a.parse_args()
    for split in args.split:extract(split,args.source,args.device)
