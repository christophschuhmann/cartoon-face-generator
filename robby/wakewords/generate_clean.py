"""Replace discarded MLS takes with independent native German Piper generations."""
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json,random
from generate_piper import plan, generate, ROOT
def clean_plan():
    rng=random.Random(4373)
    singles={'train':['thorsten','kerstin','karlsson'],'val':['pavoque'],'test':['ramona','eva_k']}
    rows=plan()
    for r in rows:
        if r['model']=='mls':
            v=rng.choice(singles[r['split']]);r.update(model=v,sid=0,voice='piper:'+v+':0')
            r['file']=r['file'].replace('/piper/','/native/')
    return rows
if __name__=='__main__':
    rows=clean_plan();(ROOT/'corpus/native.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    jobs=[]
    for voice,rr in groupby(sorted(rows,key=lambda r:r['model']),lambda r:r['model']):
        rr=list(rr);k=3 if voice in ('thorsten','kerstin','karlsson') else 1;jobs.extend((voice,rr[i::k]) for i in range(k))
    with ProcessPoolExecutor(12) as pool:
        for n in pool.map(generate,jobs): print('finished',n,flush=True)
