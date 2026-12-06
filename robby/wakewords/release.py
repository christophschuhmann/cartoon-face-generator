"""Freeze models on validation; export ONNX and score the held-out split afterwards."""
import argparse,hashlib,itertools,json,os,shutil
from collections import Counter
import numpy as np
import torch
from torch import nn
from frontend import ROOT,RES,session
from train import Evaluation,ConvAttentionClassifier
from stream_train import restreak

NAMES={'hey':'hey_robby','los':'los_bitte'}
EVAL_SOURCES=['native','hv','accent','context','silero']
OUTPUT=ROOT/'models'
def write(path,val):
    path.write_text(json.dumps(val,indent=2,ensure_ascii=False)+'\n')

def model_at(name,word):
    path=ROOT/name;record=json.loads((path/'selection.json').read_text())[word]
    m=ConvAttentionClassifier(layer_dim=record['dim'],n_blocks=1)
    m.load_state_dict(torch.load(path/(word+'.pt'),map_location='cpu',weights_only=True))
    return m.eval()

class Average(nn.Module):
    def __init__(self,names,word):
        super().__init__();self.parts=nn.ModuleList([model_at(n,word) for n in names])
    def forward(self,x):
        return torch.stack([head(x) for head in self.parts]).mean(0)

def average_raw(parts):
    return {'single':np.mean([p['single'] for p in parts],axis=0),
            'bg_single':[np.mean(v,axis=0) for v in zip(*[p['bg_single'] for p in parts])]}

def freeze(args):
    opts=[];winners={}
    torch.backends.mha.set_fastpath_enabled(False)
    for scale,names in [(1,args.normal.split(',')),(32768,args.pcm.split(','))]:
        if not any(names):continue
        os.environ['WAKE_FEATURES_DIR']='features' if scale==1 else 'features-pcm'
        ev=Evaluation('val',EVAL_SOURCES,'cuda:'+args.device)
        for word in NAMES:
            source={}
            for name in names:
                mod=model_at(name,word).to(ev.X.device)
                ev.t=np.arange(2,ev.shape[1]+1)*.16
                pred=ev.score(mod);source[name]={k:pred[k] for k in ('single','bg_single')}
            for length in (1,2):
                for candidate in itertools.combinations(names,length):
                    raw=average_raw([source[n] for n in candidate])
                    for hits in (2,3,4):
                        p=restreak(ev,raw,hits);key,t,m=ev.select(p,word)
                        run=dict(components=list(candidate),pcm_scale=scale,hits=hits,threshold=t,validation=m)
                        # Prefer a single head and short confirmation when performance is similar.
                        ordering=(key[0],key[1]-.012*(length-1)-.002*(hits-2))
                        opts.append(dict(word=word,**run))
                        if word not in winners or ordering>winners[word][0]:winners[word]=(ordering,run)
        del ev;torch.cuda.empty_cache()
    OUTPUT.mkdir(exist_ok=True)
    records={w:x[1] for w,x in winners.items()}
    write(OUTPUT/'frozen.json',records)
    write(ROOT/'reports/final-validation.json',opts)
    print(json.dumps(records,indent=2),flush=True)

def export():
    frozen=json.loads((OUTPUT/'frozen.json').read_text())
    profile={}
    for word,run in frozen.items():
        name=NAMES[word];m=Average(run['components'],word).eval()
        torch.backends.mha.set_fastpath_enabled(False)
        file=OUTPUT/(name+'.onnx');sample=torch.zeros(1,16,96)
        torch.onnx.export(m,sample,str(file),input_names=['embeddings'],output_names=['score'],opset_version=17,
            dynamic_axes={'embeddings':{0:'batch'},'score':{0:'batch'}},dynamo=False)
        head=session(file);m.eval()
        errors=[]
        for batch in (1,9):
            x=torch.randn(batch,16,96)
            with torch.inference_mode():ref=m(x).numpy()
            actual=head.run(None,{'embeddings':x.numpy()})[0]
            assert actual.shape==(batch,1)
            errors.append(float(np.abs(ref-actual).max()))
        assert max(errors)<2e-5,errors
        profile[name]=dict(type='livekit_embeddings',pcm_scale=run['pcm_scale'],hits=run['hits'],threshold=run['threshold'],
            file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),bytes=file.stat().st_size,
            parameter_count=sum(p.numel() for p in m.parameters()),onnx_max_test_error=max(errors))
    for f in ('melspectrogram.onnx','embedding_model.onnx'):shutil.copyfile(RES/f,OUTPUT/f)
    config=dict(sample_rate=16000,window_samples=32000,hop_samples=2560,cooldown_seconds=2,
        frontend_sha256={f:hashlib.sha256((OUTPUT/f).read_bytes()).hexdigest() for f in ('melspectrogram.onnx','embedding_model.onnx')},
        profiles={'default':profile})
    write(OUTPUT/'config.json',config)

def evaluate(args):
    frozen=json.loads((OUTPUT/'frozen.json').read_text());summary={}
    torch.backends.mha.set_fastpath_enabled(False)
    for scale in sorted({m['pcm_scale'] for m in frozen.values()}):
        feat='features' if scale==1 else 'features-pcm'
        os.environ['WAKE_FEATURES_DIR']=feat
        ev=Evaluation('test',EVAL_SOURCES,'cuda:'+args.device)
        for word,run in frozen.items():
            if run['pcm_scale']!=scale:continue
            ev.t=np.arange(2,ev.shape[1]+1)*.16;m=Average(run['components'],word).to(ev.X.device).eval()
            p=restreak(ev,ev.score(m),run['hits']);metrics,details=ev.metrics(p,word,run['threshold'],True)
            clean_delays=[d['lag_ms'] for d in details if d['hit'] and d['view']=='clean']
            all_delays=[d['lag_ms'] for d in details if d['hit']]
            metrics['median_delay_ms']=round(float(np.median(all_delays)),1) if all_delays else None
            metrics['p90_delay_ms']=round(float(np.percentile(all_delays,90)),1) if all_delays else None
            metrics['hard_examples']={}
            from qc_hv import normalize
            for phrase in ('Hey Body','Hey Modi','Hey Dodi','Hey Bobby','Hey Buddy','Los danke','Bitte los','Los jetzt','Bloß bitte'):
                ids=[d for d in details if d['group']==word+'_conf' and normalize(d['phrase'])==normalize(phrase)]
                if ids:metrics['hard_examples'][phrase]=dict(n=len(ids),triggers=sum(d['triggered'] for d in ids))
            scores=m(ev.X[:1]).detach().cpu().numpy()
            actual=session(OUTPUT/(NAMES[word]+'.onnx')).run(None,{'embeddings':ev.X[:1].cpu().numpy()})[0]
            assert np.allclose(scores,actual,atol=2e-5)
            metrics['unique_positive_takes']=len({d['id'] for d in details if d['group']==word})
            output=ROOT/'reports'/f'test-{word}-clips.jsonl';output.write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in details))
            summary[NAMES[word]]=metrics
        del ev;torch.cuda.empty_cache()
    write(ROOT/'reports/held-out.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['freeze','export','test']);a.add_argument('--device',default='1')
    a.add_argument('--normal',default='models-pilot,models-full,models-balanced,models-stream');a.add_argument('--pcm',default='models-pcm');args=a.parse_args()
    {'freeze':lambda:freeze(args),'export':export,'test':lambda:evaluate(args)}[args.stage]()
