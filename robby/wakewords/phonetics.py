"""Elicit /he:j/ and /he:/ in German Piper for the intended words “Hey Robby”."""
from concurrent.futures import ProcessPoolExecutor
import json,random,re
from generate_piper import ROOT,PHRASES,generate
from generate_context import TRAIN,HOLD
def main():
    rows=[];rng=random.Random(822721)
    for split,speakers,n in [('train',['thorsten','kerstin','karlsson'],1700),('val',['pavoque'],180),('test',['ramona','eva_k','miro','audio_book'],400)]:
        for group,count in [('hey',n),('hey_conf',n),('other',n//4),('los_conf',n//4)]:
            for i in range(count):
                v=rng.choice(speakers);pref=rng.choice(['Hej','Hej','Heh','He','Hej'])
                if group=='hey':tail=rng.choice(['Robbi','Robby','Robbi','Robbie']);phrase=pref+(' ' if i%4 else ', ')+tail
                elif group=='hey_conf':
                    choices=[s for s in PHRASES[group] if s.startswith('Hey') and s!='Hey'];phrase=pref+rng.choice(choices)[3:]
                else:phrase=rng.choice(PHRASES[group])
                if i%5==0:phrase=rng.choice(['Na dann, ','Hör mal, ','Okay, ','Du da, '])+phrase
                uid=f'pronun_{split}_{group}_{i:05d}'
                rows.append(dict(id=uid,voice='piper:'+v+':0' if v not in ('miro','audio_book') else 'external:'+v,model=v,group=group,phrase=phrase,canonical='Hey Robby' if group=='hey' else phrase,
                    engine='piper-phonetic',split=split,sid=0,length=rng.uniform(.78,1.26),noise=rng.uniform(.36,.78),noise_w=rng.uniform(.36,.75),
                    end=rng.choice('.!?'),seed=rng.getrandbits(30),file=f'corpus/phonetic/{uid}.flac'))
    (ROOT/'corpus/phonetic.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    tasks=[]
    for v in set(r['model'] for r in rows):
        rr=[r for r in rows if r['model']==v];tasks.extend((v,rr[i::2]) for i in range(2))
    with ProcessPoolExecutor(10) as ex:list(ex.map(generate,tasks))
    print(len(rows),flush=True)
if __name__=='__main__':main()
