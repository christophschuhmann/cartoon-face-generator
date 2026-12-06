"""Audit generated TTS labels using a separate recognizer, with a conservative spelling map."""
import argparse, json,base64,re,time
from pathlib import Path
import numpy as np
import soundfile as sf
from urllib.request import Request,urlopen
from prepare import ROOT

def normalize(s):
    s=re.sub(r'[^\w]+',' ',s.casefold()).strip()
    return ' '.join({'robbi':'robby','robbie':'robby','robb i':'robby','robb y':'robby','robi':'robby','robby':'robby','hi':'hey','hei':'hey','gehts':'gehts'}.get(w,w) for w in s.split()).replace('geht s','gehts')
def run(watch, source, split=None):
    audit=ROOT/f'reports/{source}-asr.jsonl'
    done={json.loads(l)['id'] for l in audit.read_text().splitlines()} if audit.exists() else set()
    while True:
        manifest=ROOT/f'corpus/{source}.jsonl'
        planned=[json.loads(l) for l in manifest.read_text().splitlines()]
        if split:planned=[r for r in planned if r['split']==split]
        rows=[r for r in planned if r['id'] not in done and (ROOT/r['file']).is_file()]
        for j in range(0,len(rows),8):
            batch=rows[j:j+8];audio=[]
            for row in batch:
                x,sr=sf.read(ROOT/row['file'],dtype='float32');assert sr==16000
                audio.append(base64.b64encode(np.pad(x,(3200,4800)).astype('<f4').tobytes()).decode())
            data=json.dumps(dict(audio=audio)).encode()
            for attempt in range(40):
                try:
                    with urlopen(Request('http://127.0.0.1:8822/batch/parakeet_redux',data,{'Content-Type':'application/json'}),timeout=100) as resp:results=json.load(resp)['results']
                    break
                except OSError:
                    if attempt==39:raise
                    time.sleep(min(4,attempt+1))
            assert len(results)==len(batch)
            with audit.open('a') as f:
                for row,result in zip(batch,results):
                    text=result['text'];accepted=normalize(row['phrase'])==normalize(text)
                    f.write(json.dumps(dict(id=row['id'],expected=row['phrase'],asr=text,accepted=accepted,asr_revision=result.get('revision')),ensure_ascii=False)+'\n');done.add(row['id'])
        if not watch or len(done)>=({'hv':840,'hvextra':1872}.get(source,len(planned))):break
        time.sleep(3)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--watch',action='store_true');a.add_argument('--source',default='hv');a.add_argument('--split',choices=['train','val','test']);args=a.parse_args();run(args.watch,args.source,args.split)
