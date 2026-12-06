"""Frame-level targets for the alternative phonetic detector, using the same frozen mel transform."""
import argparse, json, random
import numpy as np
from features import ROOT,manifest,seed,read,Mixer
from frontend import Frontend

def quantize(db):
    return np.rint((np.clip(db,-56,23.6875)+56)*3.2).astype('uint8')

def save(split,source,engine):
    dst=ROOT/'mel-data'
    dst.mkdir(exist_ok=True)
    bg=[r for f in sorted((ROOT/'corpus/background').glob('*.jsonl')) for r in manifest(f) if r['split']==split]
    mix=Mixer(bg)
    if source=='background':
        rows=bg
        items=[(r,k) for r in rows for k in (range(6) if split=='train' else ['continuous'])]
    else:
        rows=[r for r in manifest(ROOT/f'corpus/{source}.jsonl') if r['split']==split]
        if source in ('hv','hvextra','accent'):
            ok={r['id'] for r in manifest(ROOT/f'reports/{source}-asr.jsonl') if r['accepted']}
            rows=[r for r in rows if r['id'] in ok]
        views=range(5 if source in ('hv','hvextra','accent') else 3) if split=='train' else ('clean','mixed')
        items=[(r,k) for r in rows for k in views]
    random.Random(18).shuffle(items)
    outputs=[];meta=[]
    bs=4 if source=="background" and split!="train" else 32
    for i in range(0,len(items),bs):
        waves=[]
        for r,v in items[i:i+bs]:
            if source=='background':
                x=read(r);end=-100
                if split=='train':
                    rng=np.random.default_rng(seed(r['id'],v,'bg'))
                    start=rng.integers(max(1,len(x)-32000+1));x=x[start:start+32000]*rng.uniform(.4,1.3)
                    x=np.pad(x,(0,32000-len(x)))
            else:
                x,end=mix.scene(r,v,split!='train')
            waves.append(x)
            meta.append({**r,'view':v,'end':end,'samples':len(x)})
        sizes=[len(x) for x in waves]
        waves=np.stack([np.pad(x,(0,max(sizes)-len(x))) for x in waves])
        db=quantize(engine.decibels(waves))
        for d,n,r in zip(db,sizes,meta[-len(sizes):]):
            frames=(n-512)//160+1
            r['frames']=frames;outputs.append(d[:frames].copy())
    path=dst/f'{split}-{source}'
    np.save(str(path)+'.npy',np.concatenate(outputs))
    path.with_suffix('.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in meta))
    print(split,source,len(meta),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sources',nargs='+',default=['native','hv','context','accent','background'])
    a.add_argument('--splits',nargs='+',default=['train','val','test']);a.add_argument('--device',default='1');args=a.parse_args()
    engine=Frontend(args.device,offline_batch=True)
    for s in args.splits:
        for src in args.sources:save(s,src,engine)
