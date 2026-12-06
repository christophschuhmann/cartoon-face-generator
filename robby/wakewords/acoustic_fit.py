"""Fit command heads to a shared short-context multilingual encoder. Test data are read only in evaluate."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from features import ROOT,manifest
from acoustic import MLP
from stream_train import restreak
from train import Evaluation
from temporal import equal_source_weights
SRC=['native','hv','accent','silero','context']
DIST=ROOT/'acoustic-release'
def data(split,src):
    mats=[];rows=[]
    for s in src:
        p=ROOT/'acoustic-data'/f'{split}-{s}'
        mats.append(np.load(p.with_suffix('.npy'),mmap_mode='r'));rows+=manifest(p.with_suffix('.jsonl'))
    return np.concatenate(mats),rows

class AEval(Evaluation):
    def __init__(self,split,sources,dev):
        x,self.rows=data(split,sources);b,self.bgrows=data(split,['background'])
        self.X=torch.as_tensor(x,device=dev);self.B=torch.as_tensor(b,device=dev)
        self.bg_index=np.r_[0,np.cumsum([r['steps'] for r in self.bgrows])]
        self.hours=sum(r['seconds'] for r in self.bgrows)/3600
        self.shape=(len(self.rows),self.rows[0]['steps'])
        self.end=np.array([r['end'] for r in self.rows])[:,None]
    @torch.inference_mode()
    def raw(self,m,word):
        k=0 if word=='hey' else 1
        def apply(x):return torch.cat([m(v.float()).sigmoid()[:,k] for v in x.split(1536)]).cpu().numpy()
        a=apply(self.X).reshape(self.shape);b=apply(self.B)
        return {'single':a,'bg_single':[b[i:j] for i,j in zip(self.bg_index[:-1],self.bg_index[1:])]}
    def pick(self,p,word):
        # Balance repeatability and false alarms; give each synthesizer a vote.
        labels=np.array([r['group'] for r in self.rows]);engines=np.array([r['engine'] for r in self.rows]);pos=labels==word;hard=labels==word+'_conf';other=~(pos|hard)
        cuts=[*np.linspace(.25,.98,36),.99,.995,.999,.9999]
        for a in (p['all'][hard],p['all'][other]):
            for f in (.005,.01,.015,.02,.025,.03):
                cuts.append(float(np.nextafter(np.sort(a)[-1-int(f*len(a))],np.float32(1))))
        cuts.extend(float(np.nextafter(v,np.float32(1))) for v in np.sort(p['peaks'])[-4:])
        best=None
        for t in cuts:
            m=self.metrics(p,word,t);hits=(p['pos']>=t)&(p['early']<t)
            macro=np.mean([hits[pos&(engines==e)].mean() for e in set(engines[pos])])
            u=.65*m['recall']+.35*macro-1.6*m['hard_fpr']-m['other_fpr']-.5*m['early_rate']-.07*m['fpph']
            key=(m['hard_fpr']<=.02 and m['other_fpr']<=.01 and m['fpph']<=1.,u)
            if best is None or key>best[0]:best=(key,float(t),m)
        return best
def fit():
    dev='cuda:1';torch.set_num_threads(2);torch.manual_seed(931);rng=np.random.default_rng(42)
    x,rows=data('train',SRC+['hvextra','background']);X=torch.as_tensor(x,device=dev)
    labels=np.array([r['label'] for r in rows]);Y=torch.as_tensor(np.stack([labels==k for k in ('hey','los')],axis=1),device=dev,dtype=torch.float32)
    groups=[np.flatnonzero(labels==k) for k in ('hey','los','hey_conf','los_conf','partial','other','ambient','ordinary')]
    weights=[equal_source_weights(rows,ii) for ii in groups]
    ev=AEval('val',SRC,dev);m=MLP().to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.004)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=16,eta_min=.00012)
    out=ROOT/'acoustic-release';out.mkdir(exist_ok=True);records=[];best={};chosen={}
    for epoch in range(1,17):
        m.train()
        for step in range(160):
            ii=np.concatenate([rng.choice(ids,n,p=p) for ids,n,p in zip(groups,(58,58,43,43,35,33,24,26),weights)])
            z=X[ii].float()
            if step%2==0:z=z*(torch.rand(len(z),1,160,device=dev)>.08)
            logits=m(z);y=Y[ii]
            loss=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*(.5+(logits.detach().sigmoid()-y).abs())).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        sch.step()
        if epoch in (2,4,7,10,13,16):
            m.eval()
            for word in ('hey','los'):
                raw=ev.raw(m,word)
                for hits in (2,3,4):
                    p=restreak(ev,raw,hits);key,t,metrics=ev.pick(p,word)
                    ordered=(key[0],key[1]-.003*(hits-2))
                    row=dict(epoch=epoch,hits=hits,threshold=t,validation=metrics)
                    records.append({'word':word,**row})
                    if word not in best or ordered>best[word]:
                        best[word]=ordered;chosen[word]=row;torch.save(m.state_dict(),out/f'{word}.pt')
                print(word,epoch,round(chosen[word]['validation']['recall'],3),chosen[word]['hits'],flush=True)
            (out/'selection.json').write_text(json.dumps(chosen,indent=2))
    (out/'candidates.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':fit()
