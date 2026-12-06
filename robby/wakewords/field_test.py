"""End-to-end evaluation of the actual shipped ONNX files, one window per device decision."""
import argparse,json,math,os,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from detect import Listener
from features import ROOT,manifest,Mixer,read,seed
from frontend import HOP
from qc_hv import normalize
LISTENER=None
def init():
    global LISTENER,MIX,CONFIG
    LISTENER=Listener(compare_tiny=True);CONFIG=json.loads((ROOT/'models/config.json').read_text())
    bg=[r for p in (ROOT/'corpus/background').glob('*.jsonl') for r in manifest(p) if r['split']=='test']
    MIX=Mixer(bg)
def process(task):
    r,view=task;bg=r['group'] in ('ambient','ordinary')
    if bg:x=read(r);end=None
    else:x,end=MIX.scene(r,view,True)
    wave=np.pad(x,(0,(-len(x))%HOP));LISTENER.reset();responses=LISTENER.feed(wave)
    out={}
    for profile in ('default','tiny'):
        counts={w:0 for w in LISTENER.models};last={w:-100 for w in counts};events={w:[] for w in counts}
        for z in responses:
            for w in counts:
                cfg=CONFIG['profiles'][profile][w];t=z['seconds']
                score=z['tiny_scores'][w] if profile=='tiny' else z['scores'][w]
                counts[w]=counts[w]+1 if score is not None and score>=cfg['threshold'] else 0
                if counts[w]>=cfg['hits'] and t-last[w]>=CONFIG['cooldown_seconds']:
                    events[w].append(t);last[w]=t
        out[profile]=events
    return dict(id=r['id'],group=r['group'],phrase=r.get('phrase',''),voice=r.get('voice'),engine=r['engine'],view=view,
        end=end,seconds=len(x)/16000,events=out,hops=len(responses),extra_hops=sum(z['acoustic_evaluated'] for z in responses))

def run(panel,workers,suffix=''):
    sources={'original':['native','hv','accent','silero','context'],'fresh':['mms','fresh'],'pronunciation':['phonetic'],'blind':['blind']}[panel]
    rows=[]
    for src in sources:
        rr=[r for r in manifest(ROOT/f'corpus/{src}.jsonl') if r['split']=='test']
        if src in ('hv','accent','silero'):
            ok={r['id'] for r in manifest(ROOT/f'reports/{src}-asr.jsonl') if r['accepted']};rr=[r for r in rr if r['id'] in ok]
        rows+=rr
    bg=([r for p in sorted((ROOT/'corpus/background').glob('*.jsonl')) for r in manifest(p) if r['split']=='test'] if panel=='original' else (manifest(ROOT/'corpus/freshbg.jsonl') if panel=='fresh' else []))
    tasks=[(r,k) for r in rows for k in ('clean','mixed')]+[(r,'continuous') for r in bg]
    rng=np.random.default_rng(16);rng.shuffle(tasks)
    output=ROOT/f'reports/field-{panel}{suffix}.jsonl';done={(r['id'],r['view']) for r in manifest(output)} if output.exists() else set()
    tasks=[t for t in tasks if (t[0]['id'],t[1]) not in done]
    with ProcessPoolExecutor(workers,initializer=init) as p,output.open('a',buffering=1) as f:
        for i,row in enumerate(p.map(process,tasks,chunksize=4)):
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
            if i and i%500==0:print(panel,i,'/',len(tasks),flush=True)
    assert len(manifest(output))==2*len(rows)+len(bg)
def summarize(panel,suffix=''):
    rows=manifest(ROOT/f'reports/field-{panel}{suffix}.jsonl')
    qa={r['id']:r['accepted'] for s in ('native','hv','accent','silero','mms','fresh','blind') if (ROOT/f'reports/{s}-asr.jsonl').exists() for r in manifest(ROOT/f'reports/{s}-asr.jsonl')}
    result={}
    for profile in ('default','tiny'):
        result[profile]={}
        for group,key in [('hey','hey_robby'),('los','los_bitte')]:
            pos=[r for r in rows if r['group']==group];hard=[r for r in rows if r['group']==group+'_conf']
            events=lambda r:r['events'][profile][key]
            def hit(r):return bool(events(r)) and -.24<=events(r)[0]-r['end']<=1
            def summary(rs):return dict(n=len(rs),hits=sum(hit(r) for r in rs),recall=sum(hit(r) for r in rs)/len(rs) if rs else None)
            bg=[r for r in rows if r['view']=='continuous'];hrs=sum(r['seconds'] for r in bg)/3600
            neg=[r for r in rows if r['view']!='continuous' and r['group']!=group and r['group']!=group+'_conf']
            delays=[1000*(events(r)[0]-r['end']) for r in pos if hit(r)]
            out=dict(**summary(pos),unique_positive_takes=len({r['id'] for r in pos}),hard_trials=len(hard),hard_false=sum(bool(events(r)) for r in hard),
                 other_trials=len(neg),other_false=sum(bool(events(r)) for r in neg),background_hours=hrs,background_alarms=sum(len(events(r)) for r in bg),
                 median_delay_ms=round(float(np.median(delays)),1) if delays else None,p90_delay_ms=round(float(np.percentile(delays,90)),1) if delays else None,
                 confirmed=summary([r for r in pos if qa.get(r['id'])]),conditions={v:summary([r for r in pos if r['view']==v]) for v in ('clean','mixed')})
            out['engines']={e:summary([r for r in pos if r['engine']==e]) for e in sorted({r['engine'] for r in pos})}
            out['examples']={}
            for phrase in ('Hey Body','Hey Modi','Hey Dodi','Hey Buddy','Hey Bobby','Los danke','Bitte los','Los jetzt','Bloß bitte'):
                rr=[r for r in hard if normalize(r['phrase'])==normalize(phrase)]
                if rr:out['examples'][phrase]=dict(n=len(rr),false=sum(bool(events(r)) for r in rr))
            result[profile][key]=out
    result['auxiliary_fraction']=sum(r['extra_hops'] for r in rows)/sum(r['hops'] for r in rows)
    (ROOT/f'reports/results-{panel}{suffix}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('panel',choices=['fresh','original','pronunciation','blind']);a.add_argument('--workers',type=int,default=10);a.add_argument('--suffix',default='');a.add_argument('--summary-only',action='store_true');args=a.parse_args()
    if not args.summary_only:run(args.panel,args.workers,args.suffix)
    summarize(args.panel,args.suffix)
