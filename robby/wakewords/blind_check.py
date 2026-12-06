"""A final eight-voice panel defined before the pronunciation-aware model is frozen."""
import json,random
from concurrent.futures import ProcessPoolExecutor
from generate_silero import render,ROOT
def main():
    rng=random.Random(938712);rows=[]
    groups={'hey':['Hey Robby','Hey, Robbi','Hej Robbi','Hej, Robby','Hi, Robby','Hey Robbie','Du da, hey Robby','Alles gut, hej Robbi'],
            'los':['Los bitte','Los, bitte','Los bitte','Na dann, los bitte'],
            'hey_conf':['Hey Body','Hej Body','Hey Dodi','Hey Modi','Hej Modi','Hey Bobby','Hey Buddy','Robby hey'],
            'los_conf':['Los danke','Bitte los','Los jetzt','Los weiter','Los morgen','Bloß bitte','Los Dieter','Lies bitte']}
    for j in range(8):
        v=f'r{800+j}'
        for g,phrases in groups.items():
            for i in range(12):
                phrase=phrases[i%len(phrases)];uid=f'blind_{v}_{g}_{i:02d}'
                rows.append(dict(id=uid,voice='silero:'+v,speaker=v,group=g,phrase=phrase,punct=rng.choice('.!?'),
                    engine='silero-reserved',split='test',seed=rng.getrandbits(30),file=f'corpus/blind/{uid}.flac'))
    with ProcessPoolExecutor(5) as pool:list(pool.map(render,[rows[i::5] for i in range(5)]))
    (ROOT/'corpus/blind.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(len(rows),flush=True)
if __name__=='__main__':main()
