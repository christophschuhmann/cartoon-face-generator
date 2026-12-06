"""Generate two supplementary voice checkpoint panels excluded from model selection."""
import json,random
from urllib.request import urlretrieve
from concurrent.futures import ProcessPoolExecutor
from generate_context import HOLD
from generate_piper import PHRASES,ROOT,generate
VOICES={'miro':('Phoonnx/pipertts_de-DE_miro','ec1f1d7527ab4b01957415812391153d84dd1f07','miro_de-DE.onnx'),
       'audio_book':('domoskanonos/piper-tts-models-de','63034c5d5e1bf46d903dd830129357c51cee9e98','de_DE-audio_book-medium.onnx')}
def main():
    rng=random.Random(631);tasks=[];rows=[]
    for v,(repo,rev,name) in VOICES.items():
        p=ROOT/'assets/piper'/v;p.mkdir(exist_ok=True)
        for f in (name,name+'.json','README.md'):
            if not (p/f).exists():urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{f}',p/f)
        rr=[]
        for g in PHRASES:
            for i in range(60):
                phr=rng.choice(HOLD[g] if g!='other' and i%3==0 else PHRASES[g])
                uid=f'external_{v}_{g}_{i:03d}';rr.append(dict(id=uid,voice='external:'+v,model=v,group=g,phrase=phr,engine='piper-external',split='test',sid=0,
                    length=rng.uniform(.8,1.22),noise=.64,noise_w=.68,end=rng.choice('.!?'),seed=rng.getrandbits(30),file=f'corpus/fresh/{uid}.flac'))
        rows+=rr;tasks.extend((v,rr[i::2]) for i in range(2))
    with ProcessPoolExecutor(4) as pool:list(pool.map(generate,tasks))
    (ROOT/'corpus/fresh.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(len(rows))
if __name__=='__main__':main()
