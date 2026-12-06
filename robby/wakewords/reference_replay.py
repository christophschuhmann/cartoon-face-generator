"""A second deterministic microphone-stream fixture with ASR-checked labels."""
import json
import numpy as np
import soundfile as sf
from qc_hv import normalize
from features import ROOT,manifest,trim,read,rms
from detect import Listener
from frontend import HOP
def main():
    rng=np.random.default_rng(945)
    rows=[]
    for src in ('hv','silero','native'):
        valid={r['id'] for r in manifest(ROOT/f'reports/{src}-asr.jsonl') if r['accepted']}
        rows+=[r for r in manifest(ROOT/f'corpus/{src}.jsonl') if r['id'] in valid and r['split']=='test']
    order=['hey','los_conf','los','hey_conf','los','hey','other','hey_conf','hey','los','los_conf','hey','los','hey_conf','los','hey']
    waves=[np.zeros(16000,'f')];truth=[]
    for i,group in enumerate(order):
        candidates=[r for r in rows if r['group']==group and r['engine']==('humaneness-small-1.1-alpha-rl' if i%2 else 'silero-de')]
        if not candidates:candidates=[r for r in rows if r['group']==group]
        row=candidates[rng.integers(len(candidates))];x=trim(read(row));begin=sum(map(len,waves))/16000
        waves.extend([x*.095/rms(x),np.zeros(35000,'f')])
        truth.append(dict(id=row['id'],phrase=row['phrase'],group=group,start=begin,end=begin+len(x)/16000))
    dest=ROOT/'examples/reference-voices.wav';sf.write(dest,np.concatenate(waves),16000)
    x=sf.read(dest,dtype='float32')[0];d=Listener();sample=d.feed(x)
    events=[dict(seconds=r['seconds'],word=k) for r in sample for k in r['events']]
    (ROOT/'examples/reference-labels.json').write_text(json.dumps(truth,indent=2))
    (ROOT/'reports/reference-native.json').write_text(json.dumps({'events':events},indent=2));print(events)
if __name__=='__main__':main()
