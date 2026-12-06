"""Check the shipped CPU listener at arbitrary producer block sizes and benchmark both heads."""
import argparse,json,platform,time
from pathlib import Path
import numpy as np
import soundfile as sf
from features import ROOT,manifest,trim,read,rms
from detect import Listener
from frontend import HOP
from qc_hv import normalize

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile',default='default');args=parser.parse_args()
    report=ROOT/'reports';out=ROOT/'examples';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(21638)
    rows=[r for r in manifest(ROOT/'corpus/native.jsonl') if r['split']=='test']
    negative=['Hey Body','Hey Modi','Hey Dodi','Los danke','Bitte los','Los jetzt']
    targets=['Hey Robby','Los bitte']
    sequence=['Hey Body','Hey Robby','Los danke','Los bitte','Hey Modi','Bitte los','Hey Dodi','Hey Robby','Los jetzt','Los bitte']
    def get(phrase,voice):
        options=[r for r in rows if normalize(r['phrase'])==normalize(phrase) and r['voice']==voice]
        return options[rng.integers(len(options))]
    ordinary={v:[r for r in rows if r['voice']==v and r['group']=='other'] for v in set(r['voice'] for r in rows)}
    audio=[np.zeros(16000,'float32')];truth=[]
    for i,phrase in enumerate(sequence):
        v=['piper:ramona:0','piper:eva_k:0'][i%2]
        row=get(phrase,v);x=trim(read(row));begin=sum(map(len,audio))/16000
        audio.append(x);target=begin+len(x)/16000
        if phrase in targets:
            extension=trim(read(ordinary[v][rng.integers(len(ordinary[v]))]));audio.append(extension)
        audio.append(np.zeros(32000,'float32'))
        truth.append(dict(id=row['id'],phrase=phrase,voice=v,start=begin,end=target,immediate_followup=phrase in targets))
    x=np.concatenate(audio);wav=out/'commands-and-confusables.wav';sf.write(wav,x,16000,subtype='PCM_16')
    x=sf.read(wav,dtype='float32')[0]
    listener=Listener(profile=args.profile);sample=[];ms=[]
    for i in range(0,len(x)-HOP+1,HOP):
        start=time.perf_counter();sample.extend(listener.feed(x[i:i+HOP]));ms.append(1000*(time.perf_counter()-start))
    listener.reset();second=[]
    for i in range(0,len(x),379):second.extend(listener.feed(x[i:i+379]))
    assert len(sample)==len(second) and all(a==b for a,b in zip(sample,second))
    events=[dict(seconds=r['seconds'],word=k) for r in sample for k in r['events']]
    for r in truth:
        r['events']=[ev for ev in events if r['start']<=ev['seconds']<r['end']+1.15]
    (out/'annotations.json').write_text(json.dumps(truth,indent=2,ensure_ascii=False))
    result=dict(hops=len(ms),hop_ms=160,cpu_compute_p50_ms=float(np.median(ms[1:])),cpu_compute_p95_ms=float(np.quantile(ms[1:],.95)),
                first_hop_ms=ms[0],hardware=platform.machine(),events=events,identical_emissions_for_379_sample_blocks=True)
    (report/('runtime.json' if args.profile=='default' else 'runtime-'+args.profile+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
