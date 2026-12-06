"""Additional accent diversity. Validate every take against independent German ASR."""
from pathlib import Path
import json, random
from concurrent.futures import ProcessPoolExecutor
from prepare import ROOT, REV
from generate_piper import PHRASES, generate
from urllib.request import urlopen
import shutil
def main():
    name='en_GB-vctk-medium.onnx';root=ROOT/'assets/piper/vctk';root.mkdir(exist_ok=True,parents=True)
    for f in (name,name+'.json','MODEL_CARD'):
        if not (root/f).exists():
            with urlopen(f'https://huggingface.co/rhasspy/piper-voices/resolve/{REV}/en/en_GB/vctk/medium/{f}',timeout=90) as s,(root/f).open('wb') as out:shutil.copyfileobj(s,out)
    # Use the model's own English voice/accent for "Hey Robby", and the German
    # phonemizer through the same shared IPA symbol inventory for German commands.
    import os
    german=ROOT/'assets/piper/vctk_de';german.mkdir(exist_ok=True)
    if not (german/name).exists():os.link(root/name,german/name)
    cfg=json.loads((root/(name+'.json')).read_text());cfg['espeak']['voice']='de'
    (german/(name+'.json')).write_text(json.dumps(cfg))
    rng=random.Random(16587);ids=list(range(cfg['num_speakers']));rng.shuffle(ids)
    pools={'train':ids[:-24],'val':ids[-24:-12],'test':ids[-12:]}
    rows=[]
    for split,sids in pools.items():
        for i in range(24*len(sids)):
            group=['hey','los','hey_conf','los_conf','hey','los','hey_conf','los_conf'][i%8]
            v='vctk_de' if group in ('los','los_conf') or i%3==0 else 'vctk'
            sid=rng.choice(sids);uid=f'accent_{split}_{i:04d}';rows.append(dict(id=uid,split=split,group=group,phrase=rng.choice(PHRASES[group]),voice=f'vctk:{sid}',engine='piper-vctk',model=v,sid=sid,length=rng.uniform(.8,1.22),noise=rng.uniform(.35,.71),noise_w=rng.uniform(.36,.8),end=rng.choice(['.','?','!']),seed=rng.getrandbits(30),file=f'corpus/accent/{uid}.flac'))
    (ROOT/'corpus/accent.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    jobs=[]
    for v in ('vctk','vctk_de'):
        rr=[r for r in rows if r['model']==v];jobs.extend((v,rr[i::3]) for i in range(3))
    with ProcessPoolExecutor(6) as pool:list(pool.map(generate,jobs))
if __name__=='__main__':main()
