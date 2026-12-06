"""Small causal log-mel network trained to recognize the end of the phrase."""
import argparse,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import ROOT,manifest
from train import Evaluation

class DelayConv(nn.Module):
    def __init__(self,channels,dilation):
        super().__init__()
        self.lookback=2*dilation
        self.conv=nn.Conv1d(channels,channels,3,dilation=dilation,bias=False)
        self.bn=nn.BatchNorm1d(channels)
    def forward(self,x):
        z=self.conv(F.pad(x,(self.lookback,0)))
        return x+F.silu(self.bn(z))

class Temporal(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.input=nn.Sequential(nn.Conv1d(32,width,1),nn.BatchNorm1d(width),nn.SiLU())
        self.layers=nn.Sequential(*[DelayConv(width,d) for d in (1,2,4,8,12,16)])
        self.out=nn.Conv1d(width,2,1)
    def forward(self,db):
        # The 32 ms STFT is causal at frame end. At 20 ms per step the
        # longest path sees 1.752 seconds, contained in the two-second buffer.
        x=(db[:,::2].clamp(-56,23.6875)+56)/35
        h=self.layers(self.input(x.transpose(1,2)))
        return self.out(h)

def load(split,sources):
    rows=[];data=[]
    for src in sources:
        name=ROOT/'mel-data'/f'{split}-{src}'
        meta=manifest(name.with_suffix('.jsonl'))
        raw=np.load(name.with_suffix('.npy'),mmap_mode='r')
        starts=np.r_[0,np.cumsum([r['frames'] for r in meta])]
        data.extend(raw[a:b] for a,b in zip(starts[:-1],starts[1:]));rows+=meta
    return rows,data

class TemporalEvaluation(Evaluation):
    def __init__(self,split,sources,device):
        self.rows,self.x=load(split,sources);self.bgrows,self.b=load(split,['background'])
        self.hours=sum(r['samples'] for r in self.bgrows)/16000/3600
        self.device=device
        self.t=np.arange(2,math.ceil(self.rows[0]['samples']/2560)+1)*.16
        self.end=np.array([r['end'] for r in self.rows])[:,None]
    @torch.inference_mode()
    def infer(self,model,sequences,rows):
        # 184 frames are the initially empty part of the 2s window.
        out=[]
        for start in range(0,len(sequences),32):
            data=sequences[start:start+32];meta=rows[start:start+32]
            steps=[math.ceil(r['samples']/2560) for r in meta]
            n=max(max(len(x) for x in data),max(steps)*16)
            batch=np.zeros((len(data),184+n,32),'uint8')
            for i,x in enumerate(data):batch[i,184:184+len(x)]=x
            X=torch.as_tensor(batch,device=self.device).float()/3.2-56
            ps=model(X).sigmoid()[:,:,98::8].cpu().numpy()
            out.extend(p[:,:count] for p,count in zip(ps,steps))
        return out
    def score_both(self,model):
        scene=np.stack(self.infer(model,self.x,self.rows));bg=self.infer(model,self.b,self.bgrows)
        output={}
        for idx,word in enumerate(('hey','los')):
            v=scene[:,idx]
            streak=np.minimum(v[:,:-1],v[:,1:])
            in_time=(self.t>=self.end-.24)&(self.t<=self.end+1)
            bp=[np.minimum(b[idx,:-1],b[idx,1:]) for b in bg]
            output[word]=dict(all=streak.max(1),pos=np.where(in_time,streak,-1).max(1),
                early=np.where(self.t<self.end-.24,streak,-1).max(1),streak=streak,bg=bp,
                peaks=np.array([x.max() if len(x) else 0 for x in bp]))
        return output

def equal_source_weights(rows,ids):
    # Avoid learning only three native German Piper voices.
    weights={'piper':.39,'piper-context':.23,'humaneness-small-1.1-alpha-rl':.25,'piper-vctk':.13,'piper-phonetic':.48,'silero-de':.18,'esc50':.5,'fleurs':.5}
    engine=np.asarray([rows[i]['engine'] for i in ids]);p=np.zeros(len(ids))
    for k in set(engine):
        sel=engine==k;p[sel]=weights[k]/sel.sum()
    return p/p.sum()

def train(args):
    device='cuda:'+args.device
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed);torch.set_num_threads(2)
    src=args.sources.split(',');rows,data=load('train',src+['background'])
    X=torch.as_tensor(np.stack(data),device=device);del data
    labels=np.array([r['group'] for r in rows]);ends=torch.tensor([r['end'] for r in rows],device=device)
    groups=[np.flatnonzero(labels==k) for k in ('hey','los','hey_conf','los_conf','other','ambient','ordinary')]
    weights=[equal_source_weights(rows,ids) for ids in groups]
    targets=torch.as_tensor(np.stack([labels==k for k in ('hey','los')],axis=1),device=device)
    valid=TemporalEvaluation('val',[s for s in src if s!='hvextra'],device)
    model=Temporal(args.width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.002)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=.00012)
    root=ROOT/args.out;root.mkdir(exist_ok=True)
    best={};chosen={};records=[]
    frame_time=torch.arange(99,device=device)[None,None,:]*.02+.032
    counts=(40,40,32,32,18,14,16)
    for epoch in range(1,args.epochs+1):
        model.train()
        for step in range(args.steps):
            ii=np.concatenate([rng.choice(g,n,p=p) for g,p,n in zip(groups,weights,counts)])
            x=X[ii].float()/3.2-56
            if rng.random()<.85:
                # Small vocal-tract/formant shifts, gain changes and random band dropout.
                off=torch.empty((len(x),1),device=device).uniform_(-2.2,2.2)
                bands=(torch.arange(32,device=device)[None,:]+off).clamp(0,31)
                lo=bands.long();hi=(lo+1).clamp(max=31)
                x=torch.lerp(x.gather(2,lo[:,None,:].expand_as(x)),x.gather(2,hi[:,None,:].expand_as(x)),(bands-lo)[:,None,:])
                x+=torch.empty((len(x),1,1),device=device).uniform_(-6,6)
                if step%3==0:
                    x=torch.where(torch.rand((len(x),1,32),device=device)<.05,-56.,x)
            delay=frame_time-ends[ii,None,None]
            positive=targets[ii,:,None]
            y=((delay>=-.04)&(delay<=.63)&positive).float()
            uncertain=((delay>-.20)&(delay<-.04)|(delay>.63)&(delay<.84))&positive
            logits=model(x);prob=logits.sigmoid()
            loss=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
            mult=(1+6*y)*(.25+(prob.detach()-y).abs()**1.25)*(~uncertain)
            loss=(loss*mult).mean()
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        sch.step()
        if epoch in {2,4,6,9,12,16,20,args.epochs}:
            model.eval();pred=valid.score_both(model)
            for word in ('hey','los'):
                key,t,m=valid.select(pred[word],word)
                run=dict(target=word,width=args.width,epoch=epoch,threshold=t,validation=m)
                records.append(run)
                print(word,epoch,round(t,4),round(m['recall'],3),round(m['hard_fpr'],3),m['bg_alarms'],flush=True)
                if word not in best or key>best[word]:
                    best[word]=key;chosen[word]=run;torch.save(model.state_dict(),root/f'{word}.pt')
            (root/'selection.json').write_text(json.dumps(chosen,indent=2))
            (root/'validation_runs.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--sources',default='native,hv,accent,context');a.add_argument('--out',default='models-temporal')
    a.add_argument('--device',default='1');a.add_argument('--width',type=int,default=48);a.add_argument('--epochs',type=int,default=16)
    a.add_argument('--steps',type=int,default=100);a.add_argument('--seed',type=int,default=713)
    train(a.parse_args())
