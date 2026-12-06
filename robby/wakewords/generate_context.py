"""Generate flowing carrier sentences; positives always end in the exact target."""
import random,json
from concurrent.futures import ProcessPoolExecutor
from generate_piper import generate,ROOT
TRAIN={
'hey':['Ach, hey Robby','Na hey Robby','Oh, hey Robby','Warte. Hey Robby','Sag mal, hey Robby','So, hey Robby','Also hey Robby','Und jetzt: hey Robby','Achtung, hey Robby','Alles klar. Hey Robby'],
'los':['Na dann los bitte','Okay, los bitte','Und jetzt los bitte','Alles klar, los bitte','Komm, los bitte','Also los bitte','Ich bin bereit. Los bitte','Fertig, los bitte','Leg los bitte','Mach schon, los bitte'],
'hey_conf':['Hey Bobby, hilf mir mal','Hey Moby, na wie geht es dir','Hallo, Hobby und Beruf','Hey Dodi, komm zurück','Hey Body, wo bist du','Hallo Robby, hier bin ich','Hey Modi, bist du da','Hey, Robert und Robin','Der kleine Robby kommt','Hörst du, Bobby','Robby, bist du da','Hey, wo sind die Roboter'],
'los_conf':['Jetzt bitte los','Okay, los danke','Na dann los jetzt','Komm, lass bitte los','Der Bus fährt gleich los','Los Leute, wir gehen','Die Bitte war ernst','Lauf bitte schnell los','Bloß nicht losfahren','Und jetzt Schluss bitte','Ich lasse jetzt los','Los, aber ganz langsam']}
HOLD={
'hey':['Perfekt, hey Robby','Danke dir. Hey Robby','Hör zu, hey Robby','Sekunde mal, hey Robby'],
'los':['Prima, los bitte','Du kannst anfangen, los bitte','Soweit fertig, los bitte','Wir sind bereit, los bitte'],
'hey_conf':['Hey Kobi, das ist gut','Hey Dobbi','Hey Rudi, komm rüber','Hey, mein Hobby','Schau mal, Robby','Hey Robert, vielen Dank','Hey Bodo, schön dich zu sehen','Hallo da, Robby'],
'los_conf':['Fahr bitte los','Los, direkt weiter','Komm los, Dieter','Lies bitte mal vor','Flussmitte','Los, besser sofort','Bitte lass los','Erst auf mein Loszeichen']}
def main():
    rng=random.Random(582);rows=[]
    for split,speakers,n in [('train',['thorsten','kerstin','karlsson'],430),('val',['pavoque'],50),('test',['ramona','eva_k'],85)]:
        for group,phrases in (TRAIN if split=='train' else HOLD).items():
            for i in range(n):
                model=rng.choice(speakers);uid=f'context_{split}_{group}_{i:04d}';rows.append(dict(id=uid,split=split,group=group,phrase=phrases[i%len(phrases)],voice='piper:'+model+':0',engine='piper-context',model=model,sid=0,length=rng.uniform(.8,1.26),noise=rng.uniform(.4,.8),noise_w=rng.uniform(.38,.75),end=rng.choice(['.','!','?']),seed=rng.getrandbits(30),file=f'corpus/context/{uid}.flac'))
    (ROOT/'corpus/context.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    jobs=[]
    for v in sorted({r['model'] for r in rows}):
        rr=[r for r in rows if r['model']==v];jobs.extend((v,rr[i::2]) for i in range(2))
    with ProcessPoolExecutor(8) as pool:list(pool.map(generate,jobs))
if __name__=='__main__':main()
