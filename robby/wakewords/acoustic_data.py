import os,argparse,json,math
from pathlib import Path
import numpy as np
import torch
from features import ROOT,manifest,Mixer,read,trim,seed,rms
from acoustic import Acoustic,mel_filters
from frontend import HOP,WINDOW

def prepare(split,sources,device):
    folder=ROOT/'acoustic-data';folder.mkdir(exist_ok=True)
    bg=[r for f in sorted((ROOT/'corpus/background').glob('*.jsonl')) for r in manifest(f) if r['split']==split]
    rows=[]
    for src in sources:
        if src=='background':rr=bg
        else:
            rr=[r for r in manifest(ROOT/f'corpus/{src}.jsonl') if r['split']==split]
            if src in ('hv','hvextra','accent','silero'):
                ok={r['id'] for r in manifest(ROOT/f'reports/{src}-asr.jsonl') if r['accepted']};rr=[r for r in rr if r['id'] in ok]
        rows.extend(rr)
    mix=Mixer(bg)
    tailrows={v:[r for r in rows if r.get('voice')==v and r['group']=='other'] for v in {r.get('voice') for r in rows}}
    g='cuda:'+device;model=Acoustic().initialize().half().eval().to(g)
    hann=torch.hann_window(400,device=g);filters=torch.as_tensor(mel_filters(),device=g)
    out=[];meta=[];buf=[];nwin=0
    def flush():
        nonlocal buf
        if not buf:return
        x=torch.as_tensor(np.stack(buf),device=g)
        m=torch.stft(x,n_fft=400,hop_length=160,window=hann,center=False,return_complex=True).abs().square()
        db=(filters@m).clamp(min=1e-10).log10().clamp(-10,2.75).transpose(1,2)
        with torch.no_grad():out.append(model(db.half()).cpu().numpy())
        buf=[]
    def add(x):
        nonlocal nwin
        buf.append(x);nwin+=1
        if len(buf)>=64:flush()
    def clip(x,end):
        return np.pad(x[max(0,end-WINDOW):min(end,len(x))],(max(0,WINDOW-end),max(0,end-len(x))))[:WINDOW]
    for n,r in enumerate(rows):
        if r['group'] in ('ambient','ordinary'):
            x=read(r)
            if split=='train':
                rng=np.random.default_rng(seed(r['id'],'negac'))
                for _ in range(8):
                    hi=max(HOP,len(x));end=rng.integers(HOP,hi+1);add(clip(x,end));meta.append({**r,'kind':'neg','label':r['group']})
            else:
                steps=math.ceil(len(x)/HOP)
                for j in range(steps):add(clip(x,(j+1)*HOP))
                meta.append({**r,'steps':steps,'seconds':len(x)/16000})
            continue
        rng=np.random.default_rng(seed(r['id'],'acoustic2'))
        views=range(3) if split=='train' else ('clean','mixed')
        for view in views:
            x,end=mix.scene(r,'a'+str(view) if split=='train' else view,split!='train')
            if split=='train':
                extras=tailrows.get(r['voice'],[])
                # In half the training scenes speech flows straight into another utterance.
                if extras and rng.random()<.54:
                    tail=trim(read(extras[rng.integers(len(extras))]));nxt=max(0,round(end*16000))+rng.integers(0,1300)
                    x=np.pad(x,(0,12000))
                    if nxt<len(x):
                        tail=tail[:len(x)-nxt];x[nxt:nxt+len(tail)]+=tail*rng.uniform(.045,.15)/rms(tail)
                else:x=np.pad(x,(0,12000))
                times=[end+rng.uniform(-.015,.50),end+rng.uniform(.05,.70)]
                labels=[r['group']]*2
                if r['group'] in ('hey','los'):
                    times.append(end-rng.uniform(.35,.8));labels.append('partial')
                else:
                    times.append(end+rng.uniform(-.7,0));labels.append(r['group'])
                for t,label in zip(times,labels):
                    j=np.clip(round(t*16000/HOP),1,len(x)//HOP)
                    add(clip(x,int(j)*HOP));meta.append({**r,'kind':view,'label':label})
            else:
                steps=math.ceil(len(x)/HOP)
                for j in range(steps):add(clip(x,(j+1)*HOP))
                meta.append({**r,'end':end,'view':view,'steps':steps})
        if n and n%3000==0:print(split,n,'/',len(rows),flush=True)
    flush();name=folder/(split+'-'+'-'.join(sources));np.save(name.with_suffix('.npy'),np.concatenate(out))
    name.with_suffix('.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in meta))
    print(split,nwin,'written',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('split');a.add_argument('sources',nargs='+');a.add_argument('--device',default='1');args=a.parse_args();prepare(args.split,args.sources,args.device)
