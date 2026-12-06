"""Fit tiny/small LiveKit heads. Choose size, epoch and threshold on validation only."""
import argparse, json, os, sys,time,math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from frontend import ROOT,windows
from features import manifest
sys.path.insert(0,str(ROOT/'assets/livekit/src'))
from livekit.wakeword.models.classifier import ConvAttentionClassifier

def arr(split,source):
    stem=ROOT/os.getenv('WAKE_FEATURES_DIR','features')/f'{split}-{source}'
    return np.load(str(stem)+'.npy',mmap_mode='r'), manifest(Path(str(stem)+'.jsonl'))
def bundle(split,sources):
    mats=[];rows=[]
    for src in sources:
        matrix,meta=arr(split,src);mats.append(matrix);rows.extend(meta)
    return np.concatenate(mats),rows
def device_array(x,device):
    return torch.as_tensor(np.asarray(x).copy(),device=device,dtype=torch.float32)
class Evaluation:
    def __init__(self,split,sources,device):
        seq,self.rows=bundle(split,sources)
        # One sequence per five-second scene, evaluated every 160 ms.
        self.count=len(seq)
        clips=np.stack([windows(x) for x in seq]);self.shape=clips.shape[:2]
        self.X=device_array(clips.reshape(-1,16,96),device)
        self.t=(1+np.arange(1,self.shape[1]))*.16
        self.end=np.array([r['end'] for r in self.rows])[:,None]
        raw,self.bgrows=arr(split,'background');pos=0;ws=[]
        for r in self.bgrows:
            n=r['sequence'];ws.append(windows(raw[pos:pos+n]));pos+=n
        self.bglen=np.array([len(w) for w in ws]);self.bg_index=np.r_[0,np.cumsum(self.bglen)]
        self.B=device_array(np.concatenate(ws),device)
        self.hours=sum(r['seconds'] for r in self.bgrows)/3600
    @torch.inference_mode()
    def score(self,model):
        def probs(X):return torch.cat([model(x)[:,0] for x in X.split(512)]).cpu().numpy()
        v=probs(self.X).reshape(self.shape);streak=np.minimum(v[:,:-1],v[:,1:])
        in_time=(self.t>=self.end-.24)&(self.t<=self.end+1)
        valid=np.where(in_time,streak,-1).max(1);early=np.where(self.t<self.end-.24,streak,-1).max(1)
        b=probs(self.B);traces=[b[i:j] for i,j in zip(self.bg_index[:-1],self.bg_index[1:])]
        bp=[np.minimum(z[:-1],z[1:]) for z in traces]
        return dict(all=streak.max(1),pos=valid,early=early,streak=streak,bg=bp,single=v,bg_single=traces,
                    peaks=np.array([x.max() if len(x) else 0 for x in bp]))
    def metrics(self,p,target,thr,full=False):
        pos=np.array([r['group']==target for r in self.rows]);hard=np.array([r['group']==target+'_conf' for r in self.rows]);other=~(pos|hard)
        hit=(p['pos']>=thr)&(p['early']<thr)
        alarms=[]
        for ix in np.flatnonzero(p['peaks']>=thr):
            last=-100
            for j in np.flatnonzero(p['bg'][ix]>=thr):
                if (j-last)*.16>=2:last=j;alarms.append((int(ix),int(j)))
        result={'recall':float(hit[pos].mean()),'hard_fpr':float((p['all'][hard]>=thr).mean()),
                'other_fpr':float((p['all'][other]>=thr).mean()),'early_rate':float((p['early'][pos]>=thr).mean()),
                'bg_alarms':len(alarms),'bg_hours':self.hours,'fpph':len(alarms)/self.hours,
                'positives':int(pos.sum()),'hits':int(hit[pos].sum()),'confusables':int(hard.sum()),'false_confusables':int((p['all'][hard]>=thr).sum())}
        if full:
            details=[]
            for i,r in enumerate(self.rows):
                on=np.flatnonzero(p['streak'][i]>=thr)
                details.append(dict(id=r['id'],group=r['group'],phrase=r.get('phrase',''),voice=r['voice'],engine=r['engine'],view=r['view'],peak=float(p['all'][i]),
                                    hit=bool(hit[i]) if pos[i] else None,triggered=bool(len(on)),lag_ms=round(1000*(self.t[on[0]]-r['end'])) if len(on) else None))
            result['by_condition']={}
            for view in ['clean','mixed']:
                ids=[i for i in np.flatnonzero(pos) if self.rows[i]['view']==view]
                result['by_condition'][view]=dict(hits=int(hit[ids].sum()),n=len(ids),recall=float(hit[ids].mean()))
            result['background_events']=[dict(id=self.bgrows[ix]['id'],category=self.bgrows[ix]['category'],seconds=round((j+getattr(self,'hits_required',2))*.16,2)) for ix,j in alarms]
            result['by_engine']={}
            for engine in sorted({r['engine'] for r in self.rows}):
                ids=[i for i in np.flatnonzero(pos) if self.rows[i]['engine']==engine]
                if ids:result['by_engine'][engine]=dict(hits=int(hit[ids].sum()),n=len(ids),recall=float(hit[ids].mean()))
            return result,details
        return result
    def select(self,p,target):
        hard=np.array([r['group']==target+'_conf' for r in self.rows])
        # Include the observed cutoffs so that a coarse threshold grid cannot miss a viable point.
        other=np.array([r['group'] not in (target,target+'_conf') for r in self.rows])
        cutoffs=[]
        for mask in (hard,other):
            values=np.sort(p['all'][mask])
            if len(values):
                for fpr in (.0025,.005,.0075,.01,.015,.025):
                    allowed=math.floor(fpr*len(values))
                    cutoffs.append(values[max(0,len(values)-allowed-1)])
        cutoffs.extend(np.sort(p['peaks'])[-4:])
        points=sorted(set([.10,.20,.30,.40,.50,.60,.70,.80,.85,.90,.93,.95,.97,.98,.99,.995,.999,.9999,
                           *[float(np.nextafter(np.float32(t),np.float32(1))) for t in cutoffs]]))
        best=None
        for t in points:
            m=self.metrics(p,target,t)
            utility=m['recall']-1.6*m['hard_fpr']-m['other_fpr']-.5*m['early_rate']-.07*m['fpph']
            good=m['hard_fpr']<=.01 and m['fpph']<=1. and m['other_fpr']<=.01
            key=(good,utility,-abs(t-.5))
            if best is None or key>best[0]:best=(key,t,m)
        return best
def fit(args):
    device='cuda:'+args.device; torch.manual_seed(61093);torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    sources=args.sources.split(',');A,rows=bundle('train',sources+['background'])
    X=device_array(A,device);del A
    ev=Evaluation('val',[s for s in sources if s!='hvextra'],device);root=ROOT/args.out;root.mkdir(exist_ok=True,parents=True)
    records=[];chosen={}
    for word in ('hey','los'):
        y=torch.tensor([r['group']==word for r in rows],device=device,dtype=torch.float32)
        groups=[np.array([i for i,r in enumerate(rows) if fn(r)]) for fn in
                (lambda r:r['group']==word,lambda r:r['group']==word+'_conf',
                 lambda r:r['group'] in ('ambient','ordinary'),lambda r:r['group'] not in (word,word+'_conf','ambient','ordinary'))]
        weights=None
        if args.balanced:
            from temporal import equal_source_weights
            weights=[equal_source_weights(rows,ii) for ii in groups]
        best=None
        for dim in [16,32]:
            torch.manual_seed(222+dim);rng=np.random.default_rng(882+dim)
            model=ConvAttentionClassifier(layer_dim=dim,n_blocks=1).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.002)
            epochs=args.epochs;steps=max(60,int(len(rows)/256))
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00012)
            for epoch in range(1,epochs+1):
                model.train()
                for step in range(steps):
                    ii=np.concatenate([rng.choice(ids,n,p=weights[k] if weights else None) for k,(ids,n) in enumerate(zip(groups,(84,74,60,38)))]);x=X[ii]
                    if step%2==0:
                        mask=(torch.rand(len(x),1,96,device=device)>.05)
                        x=x*mask
                    prob=model(x)[:,0];loss=F.binary_cross_entropy(prob,y[ii],reduction='none')
                    loss=(loss*(1+.4*(prob.detach()-y[ii]).abs())).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
                schedule.step()
                if epoch in {2,5,8,11,14,epochs}:
                    model.eval();pred=ev.score(model);key,t,m=ev.select(pred,word)
                    run=dict(target=word,dim=dim,epoch=epoch,threshold=t,validation=m)
                    records.append(run);print(word,dim,epoch,'thr',round(t,4),'rec',round(m['recall'],3),'hard',round(m['hard_fpr'],3),'alarms',m['bg_alarms'],flush=True)
                    if best is None or key>best:
                        best=key;chosen[word]=run;torch.save(model.state_dict(),root/f'{word}.pt')
    (root/'selection.json').write_text(json.dumps(chosen,indent=2))
    (root/'validation_runs.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--balanced',action='store_true');a.add_argument('--sources',default='native,hv,accent');a.add_argument('--out',default='models');a.add_argument('--device',default='1');a.add_argument('--epochs',type=int,default=14);fit(a.parse_args())
