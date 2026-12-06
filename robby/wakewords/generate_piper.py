"""Generate individual German utterances. Each synthesis has its own sampling settings."""
import json, os, sys, random, math, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from prepare import ROOT
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

PHRASES={
 'hey':['Hey Robby','Hey, Robby','Hey Robbie','Hey, Robbi'],
 'los':['Los bitte','Los, bitte'],
 'hey_conf':['Hey Body','Hey Buddy','Hey Modi','Hey Dodi','Hey Bobby','Hey Hobby','Hey Rudi','Hey Ronny','Hey Tommy','Hey Toby','Hey Rocky','Hey Lobby','Hey Olli','Hey Robin','Hey Robert','Hey Rosi','Hey Moby','Hey Dobby','Hey Roxy','Hey Roboter','Robby','Na Robby','Guten Tag Robby','Robby hey','Hallo Robby','Hey','Hej Moni','Hey Bubi'],
 'los_conf':['Los danke','Los jetzt','Los geht’s','Los geht es','Los komm','Los weiter','Los mal','Los damit','Los doch','Los sofort','Los rennen','Los','Bitte los','Bitte leg los','Bitte','Bloß bitte','Lass bitte','Hör bitte','Laut bitte','Leise bitte','Lauf bitte','Was bitte','Du musst bitte','Schluss bitte','Große Bitte','Noch eine Bitte','Los Leute','Na dann los','Bitte schön','Das Los gewinnt'],
 'other':['Mach das Licht an','Wie spät ist es','Danke für deine Hilfe','Heute ist Sonntag','Die Musik ist zu laut','Kannst du mich hören','Das Wasser kocht','Der Bus kommt später','Dort fährt ein Auto','Lass uns etwas spielen','Im Fernsehen laufen Nachrichten','Wir essen zu Mittag','Ich hole die Zeitung','Gehen wir einkaufen','Das ist eine gute Idee','Guten Morgen','Bis morgen','Halt mal kurz','Sei so lieb','Er hat ganz leise gesprochen','Wie geht es dir','Ich bin gleich wieder da','Das Fenster steht offen','Was soll ich machen','Das ist eine neue Aufgabe','Wir treffen uns vor dem Haus']}
def plan():
    groups={'train':(2700,2700,2250,2250,1200),'val':(320,320,480,480,240),'test':(440,440,620,620,360)}
    ids=list(range(236));random.Random(7719).shuffle(ids)
    pools={'train':(ids[:174],['thorsten','kerstin','karlsson']), 'val':(ids[174:203],['pavoque']), 'test':(ids[203:],['ramona','eva_k'])}
    rows=[]
    for split,(n_by_class) in groups.items():
        r=random.Random(58212+len(rows));speakers,singles=pools[split]
        for group,count in zip(PHRASES,n_by_class):
            for i in range(count):
                v=r.choice(singles) if r.random()<.24 else 'mls';sid=r.choice(speakers) if v=='mls' else 0
                phrase=PHRASES[group][i%len(PHRASES[group])]
                uid=f'{split}_{group}_{i:05d}'
                rows.append(dict(id=uid,split=split,group=group,phrase=phrase,voice=f'piper:{v}:{sid}',engine='piper',
                    file=f'corpus/piper/{split}/{uid}.flac',model=v,sid=sid,length=round(r.uniform(.76,1.28),4),
                    noise=round(r.uniform(.31,.87),4),noise_w=round(r.uniform(.34,.86),4),end=r.choice(['.','!','?']),seed=r.getrandbits(30)))
    return rows

def generate(bucket):
    import onnxruntime as ort
    from piper import PiperVoice
    from piper.config import SynthesisConfig, PiperConfig
    model,rows=bucket
    path=next((ROOT/'assets/piper'/model).glob('*.onnx')); opt=ort.SessionOptions()
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    v=PiperVoice(ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider']),PiperConfig.from_dict(json.loads(Path(str(path)+'.json').read_text())))
    for d in rows:
        dst=ROOT/d['file']
        if dst.is_file():continue
        dst.parent.mkdir(exist_ok=True,parents=True)
        ort.set_seed(d['seed'])
        config=SynthesisConfig(speaker_id=d['sid'],noise_scale=d['noise'],noise_w_scale=d['noise_w'],length_scale=d['length'])
        audio=np.concatenate([c.audio_float_array for c in v.synthesize(d['phrase']+d['end'],config)])
        g=math.gcd(16000,v.config.sample_rate)
        x=resample_poly(audio,16000//g,v.config.sample_rate//g)
        tmp=dst.with_suffix('.partial');sf.write(tmp,x,16000,format='FLAC',subtype='PCM_16');tmp.replace(dst)
    return len(rows)
if __name__=='__main__':
    rows=plan();(ROOT/'corpus/piper.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    # Split the large multispeaker model across workers; each worker owns one session.
    jobs=[]
    for model,entries in groupby(sorted(rows,key=lambda x:x['model']),lambda x:x['model']):
        entries=list(entries);k=10 if model=='mls' else 1
        jobs.extend((model,entries[i::k]) for i in range(k))
    with ProcessPoolExecutor(12) as pool:
        for n in pool.map(generate,jobs):print('completed shard',n,flush=True)
