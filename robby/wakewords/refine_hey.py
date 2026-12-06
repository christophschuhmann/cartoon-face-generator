"""Choose the Hey pronunciation mixture only on development recordings, then export."""
import hashlib,json,shutil
import numpy as np
import torch
from torch import nn
from calibrate import both,fuse,CORE,checked
from release import Average,model_at,EVAL_SOURCES,OUTPUT,write
from train import Evaluation
from acoustic_fit import AEval
from stream_train import restreak
from frontend import ROOT,session
from qc_hv import normalize
class PronunciationMix(nn.Module):
    def __init__(self,prior,alpha):
        super().__init__();self.prior=Average(prior,'hey');self.specialist=model_at('models-phonetic','hey');self.alpha=alpha
    def forward(self,x):return self.prior(x)*(1-self.alpha)+self.specialist(x)*self.alpha

def optimize():
    dev='cuda:1';torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    src=EVAL_SOURCES+['phonetic'];ev=Evaluation('val',src,dev);ae=AEval('val',src,dev)
    f=json.loads((OUTPUT/'frozen.json').read_text());old,aux=both(ev,ae,'hey',f,dev);del ae
    ev.t=np.arange(2,ev.shape[1]+1)*.16
    new=ev.score(model_at('models-phonetic','hey').to(dev))
    qa=checked();groups=np.array([r['group'] for r in ev.rows]);eng=np.array([r['engine'] for r in ev.rows])
    pos=groups=='hey';hard=groups=='hey_conf';other=(~pos)&(~hard)
    verified=np.array([qa.get(r['id'],False) for r in ev.rows])&pos
    def core_phrase(r):
        phon=normalize(r['phrase'])
        for variant in ('hej ','heh ','he '):phon=phon.replace(variant,'hey ')
        return r['group']=='hey_conf' and any(phon.endswith(v) for v in CORE['hey'])
    core=np.asarray([core_phrase(r) for r in ev.rows]);best={}
    for alpha in (0.,.35,.65,1.):
        small=fuse(old,new,alpha)
        for w in (0.,.25,.5):
            mixed=fuse(small,aux,w)
            for n in (2,3,4):
                p=restreak(ev,mixed,n)
                cuts=[*np.linspace(.10,.99,51),.995,.999,.9999]
                for mask in (core,hard,other):
                    values=np.sort(p['all'][mask])
                    for frac in (.005,.01,.015,.02,.03,.045):
                        cuts.append(float(np.nextafter(values[-1-int(len(values)*frac)],np.float32(1))))
                cuts+=list(np.nextafter(np.sort(p['peaks'])[-5:],np.float32(1)))
                for t in set(map(float,cuts)):
                    m=ev.metrics(p,'hey',t);hit=(p['pos']>=t)&(p['early']<t)
                    variants=hit[pos&(eng=='piper-phonetic')].mean()
                    sr=np.mean([hit[pos&(eng==s)].mean() for s in set(eng[pos])])
                    cr=(p['all'][core]>=t).mean()
                    ok=cr<=.015 and m['hard_fpr']<=.045 and m['other_fpr']<=.01 and m['bg_alarms']==0
                    obj=.3*m['recall']+.25*sr+.25*hit[verified].mean()+.2*variants-.3*m['early_rate']-.65*m['hard_fpr']-.003*(n-2)
                    key=(ok,obj);profile='tiny' if not w else 'default'
                    if profile not in best or key>best[profile][0]:
                        best[profile]=(key,dict(alpha=alpha,acoustic_weight=w,threshold=t,hits=n,validation=m,phonetic_recall=float(variants),macro=float(sr)))
    sel={k:r[1] for k,r in best.items()};write(OUTPUT/'pronunciation-validation.json',sel)
    config=json.loads((OUTPUT/'config.json').read_text())
    # Keep the actual strict checkpoint under its old filename.
    strict_file=OUTPUT/'hey_robby_strict.onnx'
    if not strict_file.exists():shutil.copyfile(OUTPUT/'hey_robby.onnx',strict_file)
    config['profiles']['strict']['hey_robby']['file']=strict_file.name
    for profile,r in sel.items():
        name='hey_robby.onnx' if profile=='tiny' else 'hey_robby_full.onnx'
        m=PronunciationMix(f['hey']['components'],r['alpha']).eval()
        path=OUTPUT/name;dummy=torch.randn(1,16,96)
        torch.onnx.export(m,dummy,str(path),input_names=['embeddings'],output_names=['score'],opset_version=17,
            dynamic_axes={'embeddings':{0:'batch'},'score':{0:'batch'}},dynamo=False)
        x=torch.randn(7,16,96);actual=session(path).run(None,{'embeddings':x.numpy()})[0]
        delta=float(np.abs(actual-m(x).detach().numpy()).max());assert delta<2e-5
        cfg=config['profiles'][profile]['hey_robby'];cfg.update(hits=r['hits'],threshold=r['threshold'],acoustic_weight=r['acoustic_weight'],
            file=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),onnx_max_test_error=delta,
            parameter_count=sum(p.numel() for p in m.parameters()))
    write(OUTPUT/'config.json',config);print(json.dumps(sel),flush=True)
if __name__=='__main__':optimize()
