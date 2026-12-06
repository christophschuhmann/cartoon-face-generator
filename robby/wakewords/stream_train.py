"""Train tiny LiveKit heads on multiple causal positions, including interrupted words."""
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from features import ROOT,manifest,Mixer,read,seed
from frontend import Frontend
from train import Evaluation,ConvAttentionClassifier,arr,device_array
from temporal import equal_source_weights

def extract(source,device):
    folder=ROOT/'sequence-data';folder.mkdir(exist_ok=True)
    bg=[r for f in sorted((ROOT/'corpus/background').glob('*.jsonl')) for r in manifest(f) if r['split']=='train']
    mix=Mixer(bg);engine=Frontend(device,offline_batch=True)
    rows=[r for r in manifest(ROOT/f'corpus/{source}.jsonl') if r['split']=='train']
    if source in ('hv','hvextra','accent','silero'):
        ok={r['id'] for r in manifest(ROOT/f'reports/{source}-asr.jsonl') if r['accepted']}
        rows=[r for r in rows if r['id'] in ok]
    tasks=[(r,k) for r in rows for k in (range(3) if source in ('hv','hvextra','accent','silero') else range(2))]
    data=[];meta=[]
    for i in range(0,len(tasks),20):
        waves=[]
        for r,v in tasks[i:i+20]:
            # Same mixer as isolated-window training, with extra buffering after
            # the utterance. This includes examples where only word one was heard.
            x,end=mix.scene(r,'stream'+str(v),False)
            tail=x[-1280:]
            if np.sqrt(np.mean(tail**2))>.035:tail=np.zeros_like(tail)
            wav=np.concatenate([x,np.tile(tail,8)])
            waves.append(wav);meta.append({**r,'view':v,'end':end})
        data.append(engine.sequence(waves).astype('float16'))
    np.save(folder/f'{source}.npy',np.concatenate(data))
    (folder/f'{source}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in meta))
    print(source,len(meta),flush=True)

def streak(prob,n):
    if len(prob)<n:return np.empty(0)
    return np.lib.stride_tricks.sliding_window_view(prob,n).min(-1)

def restreak(ev,raw,n):
    values=np.lib.stride_tricks.sliding_window_view(raw['single'],n,axis=1).min(-1)
    ev.t=np.arange(n,raw['single'].shape[1]+1)*.16
    ev.hits_required=n
    ok=(ev.t>=ev.end-.24)&(ev.t<=ev.end+1)
    bg=[streak(z,n) for z in raw['bg_single']]
    return dict(pos=np.where(ok,values,-1).max(1),all=values.max(1),early=np.where(ev.t<ev.end-.24,values,-1).max(1),
        streak=values,bg=bg,peaks=np.array([a.max() if len(a) else 0 for a in bg]))

def train(args):
    device='cuda:'+args.device;torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    src=args.sources.split(',');parts=[];rows=[]
    for s in src:
        p=ROOT/'sequence-data'/s;parts.append(np.load(p.with_suffix('.npy'),mmap_mode='r'));rows+=manifest(p.with_suffix('.jsonl'))
    X=torch.as_tensor(np.concatenate(parts),device=device);del parts
    B,brows=arr('train','background');B=device_array(B,device)
    groups=np.array([r['group'] for r in rows])
    ends=np.array([r['end'] for r in rows])
    ev=Evaluation('val',[s for s in src if s!='hvextra'],device)
    root=ROOT/args.out;root.mkdir(exist_ok=True)
    records=[];chosen={}
    for word in ('hey','los'):
        otherword='los' if word=='hey' else 'hey'
        groupsets=[np.flatnonzero(groups==g) for g in (word,word+'_conf',word,otherword,'other')]
        weights=[equal_source_weights(rows,ii) for ii in groupsets]
        best=None
        for dim in (16,32):
            rng=np.random.default_rng(625+dim);torch.manual_seed(625+dim)
            model=ConvAttentionClassifier(layer_dim=dim,n_blocks=1).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.002)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=.00012)
            for epoch in range(1,args.epochs+1):
                model.train()
                for step in range(120):
                    ix=[];ti=[];ys=[]
                    for k,(g,n) in enumerate(zip(groupsets,(75,61,29,25,26))):
                        i=rng.choice(g,n,p=weights[k]);e=ends[i]
                        if k==0:t=e+rng.uniform(-.02,.58,n)
                        elif k==2:t=e-rng.uniform(.36,1.05,n)
                        else:t=e+rng.uniform(-.8,.78,n)
                        index=np.clip(np.rint(t/.16).astype(int)-1,0,(X.shape[1]-16)//2)
                        ix.extend(i);ti.extend(index);ys.extend([float(k==0)]*n)
                    ii=torch.as_tensor(np.asarray(ix),device=device)[:,None]
                    offsets=torch.as_tensor(np.asarray(ti),device=device)[:,None]*2+torch.arange(16,device=device)[None,:]
                    features=torch.cat([X[ii,offsets].float(),B[rng.integers(len(B),size=40)]],dim=0)
                    labels=torch.tensor(ys+[0.]*40,device=device)
                    if step%2==0:features*=torch.rand(len(features),1,96,device=device)>.045
                    p=model(features)[:,0]
                    loss=F.binary_cross_entropy(p,labels,reduction='none')
                    loss=(loss*(.6+(p.detach()-labels).abs())).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
                sch.step()
                if epoch in {2,4,7,10,14,args.epochs}:
                    model.eval()
                    ev.t=np.arange(2,ev.shape[1]+1)*.16
                    raw=ev.score(model)
                    for hits in (2,3,4):
                        pred=restreak(ev,raw,hits);key,t,m=ev.select(pred,word)
                        run=dict(target=word,dim=dim,epoch=epoch,threshold=t,hits=hits,validation=m)
                        records.append(run)
                        if best is None or key>best:
                            best=key;chosen[word]=run;torch.save(model.state_dict(),root/f'{word}.pt')
                    print(word,dim,epoch,'best',round(chosen[word]['validation']['recall'],3),chosen[word]['hits'],flush=True)
                    (root/'selection.json').write_text(json.dumps(chosen,indent=2))
                    (root/'validation_runs.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--extract',nargs='+');a.add_argument('--device',default='1');a.add_argument('--epochs',type=int,default=14)
    a.add_argument('--out',default='models-stream');a.add_argument('--sources',default='native,hv,accent,context,hvextra,silero')
    args=a.parse_args()
    if args.extract:
        for src in args.extract:extract(src,args.device)
    else:train(args)
