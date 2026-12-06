"""Calibrate the second deployment profile using development voices and user-specified near misses."""
import argparse,json,os
import numpy as np
import torch
from features import ROOT,manifest
from release import Average,OUTPUT,NAMES,EVAL_SOURCES,write
from train import Evaluation
from acoustic_fit import AEval,MLP,DIST
from qc_hv import normalize
from stream_train import restreak
CORE={'hey':{'hey body','hey modi','hey dodi','hey buddy','hey bobby','robby hey'},
      'los':{'los danke','bitte los','los jetzt','los weiter','los doch','los sofort','los damit','los mal','los komm'}}
def checked():
    rows={}
    for s in ('native','hv','hvextra','accent','silero','mms','fresh'):
        f=ROOT/f'reports/{s}-asr.jsonl'
        if f.exists():rows.update({r['id']:r['accepted'] for r in manifest(f)})
    return rows

def both(ev,ae,word,frozen,device):
    ev.t=np.arange(2,ev.shape[1]+1)*.16
    tiny=ev.score(Average(frozen[word]['components'],word).to(device).eval())
    net=MLP().to(device);net.load_state_dict(torch.load(DIST/(word+'.pt'),map_location=device,weights_only=True));net.eval()
    ac=ae.raw(net,word)
    order={(r['id'],r['view']):i for i,r in enumerate(ae.rows)}
    ii=[order[r['id'],r['view']] for r in ev.rows];ac['single']=ac['single'][ii]
    bg={r['id']:j for j,r in enumerate(ae.bgrows)}
    ac['bg_single']=[ac['bg_single'][bg[r['id']]] for r in ev.bgrows]
    return tiny,ac

def fuse(a,b,w):
    return {'single':(1-w)*a['single']+w*b['single'],
            'bg_single':[(1-w)*x+w*y for x,y in zip(a['bg_single'],b['bg_single'])]}

def tune():
    device='cuda:1';os.environ['WAKE_FEATURES_DIR']='features'
    torch.backends.mha.set_fastpath_enabled(False);frozen=json.loads((OUTPUT/'frozen.json').read_text())
    ev=Evaluation('val',EVAL_SOURCES,device);ae=AEval('val',EVAL_SOURCES,device);qc=checked();selection={}
    for word in NAMES:
        a,b=both(ev,ae,word,frozen,device);groups=np.array([r['group'] for r in ev.rows]);verified=np.array([qc.get(r['id'],False) for r in ev.rows])
        core=np.array([r['group']==word+'_conf' and normalize(r['phrase']) in CORE[word] for r in ev.rows])
        pos=groups==word;neg=groups==word+'_conf';other=~(pos|neg)
        voices=np.array([r['voice'] for r in ev.rows]);engines=np.array([r['engine'] for r in ev.rows]);best={}
        for w in (0.,.25,.5,.75):
            raw=fuse(a,b,w)
            for n in (2,3,4):
                p=restreak(ev,raw,n)
                cuts=[*np.linspace(.10,.99,51),.995,.999,.9999]
                for mask in (core,neg,other):
                    values=np.sort(p['all'][mask])
                    for frac in (.005,.01,.02,.03,.04,.05):
                        cuts.append(float(np.nextafter(values[-1-int(len(values)*frac)],np.float32(1))))
                cuts+=list(np.nextafter(np.sort(p['peaks'])[-5:],np.float32(1)))
                for t in set(map(float,cuts)):
                    m=ev.metrics(p,word,t);hit=(p['pos']>=t)&(p['early']<t)
                    core_fpr=float(np.mean(p['all'][core]>=t))
                    macro=float(np.mean([hit[pos&(engines==e)].mean() for e in set(engines[pos])]))
                    verified_recall=float(hit[pos&verified].mean())
                    # No tuning on test. In command mode "los bitte" is active
                    # only after waking, so allow one validation background alert.
                    allowed=0 if word=='hey' else 1
                    ok=(core_fpr<=.015 and m['hard_fpr']<=.045 and m['other_fpr']<=.01 and m['bg_alarms']<=allowed)
                    score=.25*m['recall']+.45*macro+.30*verified_recall-.28*m['early_rate']-.65*m['hard_fpr']-.004*(n-2)
                    typ='tiny' if w==0 else 'fusion'
                    key=(ok,score)
                    if typ not in best or key>best[typ][0]:
                        best[typ]=(key,dict(weight=w,hits=n,threshold=t,validation=m,core_fpr=core_fpr,macro=macro,verified_recall=verified_recall))
        key,choice=best['fusion']
        if best['tiny'][0][0] and (not key[0] or best['tiny'][0][1]+.035>=key[1]):choice=best['tiny'][1]
        selection[word]={'deployment':choice,'tiny':best['tiny'][1],'fusion':best['fusion'][1]}
    write(OUTPUT/'profile-validation.json',selection)
    print(json.dumps(selection,indent=2))
if __name__=='__main__':tune()
