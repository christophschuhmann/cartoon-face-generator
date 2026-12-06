"""Resumable parallel local CPU quality audit. Never sends recordings off this host."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,os
import numpy as np
import soundfile as sf
from qc_hv import normalize,ROOT
REV='2bf128600aac4b16946f7ed8372e56117fe5e23b'
def audit(task):
    source,part,rows=task
    import torch,moondream
    torch.set_num_threads(2)
    root=Path.home()/'.cache/robby-photon/models/models--moondream--parakeet-redux/snapshots'/REV
    model=moondream.photon('moondream/parakeet-redux',model_path=str(root),device='cpu',cpu_threads=2,single_pass_batch_capacity=1,decode_path='native')
    try:
        with (ROOT/f'reports/{source}-part-{part}.jsonl').open('a',buffering=1) as out:
            for r in rows:
                x,sr=sf.read(ROOT/r['file'],dtype='float32')
                wave=np.pad(x,(3200,4800))
                res=model.transcribe(audio=wave,sample_rate=sr,timestamps='word')
                line=dict(id=r['id'],expected=r['phrase'],asr=res['text'],accepted=normalize(r['phrase'])==normalize(res['text']),asr_revision=REV)
                out.write(json.dumps(line,ensure_ascii=False)+'\n')
    finally:model.close()
def main():
    a=argparse.ArgumentParser();a.add_argument('source');a.add_argument('--workers',type=int,default=5);args=a.parse_args()
    source=args.source;audit_file=ROOT/f'reports/{source}-asr.jsonl'
    def merge():
        data={}
        for p in [audit_file,*sorted((ROOT/'reports').glob(f'{source}-part-*.jsonl'))]:
            if p.exists():
                for l in p.read_text().splitlines():
                    row=json.loads(l);data[row['id']]=row
        return data
    done=merge()
    task=[r for l in (ROOT/f'corpus/{source}.jsonl').read_text().splitlines() if (r:=json.loads(l))['id'] not in done]
    with ProcessPoolExecutor(args.workers) as pool:list(pool.map(audit,[(source,i,task[i::args.workers]) for i in range(args.workers)]))
    rows=merge();file=audit_file.with_suffix('.partial')
    file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows.values()));file.replace(audit_file)
    print(source,len(rows),flush=True)
if __name__=='__main__':main()
