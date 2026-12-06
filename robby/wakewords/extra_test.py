"""Fresh model-family test set reserved for the second experiment."""
import json,random,hashlib
from pathlib import Path
from urllib.request import urlretrieve
import soundfile as sf
import torch
from generate_piper import PHRASES,ROOT
from generate_context import HOLD
REV='5cbe521869fcf9da4b2b3e85d7810e3005a121dc'
def main():
    from transformers import VitsModel, AutoTokenizer
    directory=ROOT/'assets/mms-de';directory.mkdir(exist_ok=True)
    for f in ('model.safetensors','config.json','vocab.json','tokenizer_config.json','special_tokens_map.json'):
        if not (directory/f).exists():urlretrieve(f'https://huggingface.co/facebook/mms-tts-deu/resolve/{REV}/{f}',directory/f)
    m=VitsModel.from_pretrained(directory,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    torch.set_num_threads(3);rows=[];rng=random.Random(36853)
    for k in ('hey','los','hey_conf','los_conf','other'):
        for i in range(72):
            phrases=HOLD[k] if k!='other' and i%3==0 else PHRASES[k]
            phrase=rng.choice(phrases);uid=f'mms_{k}_{i:03d}';file=f'corpus/mms/{uid}.flac';dst=ROOT/file;dst.parent.mkdir(exist_ok=True,parents=True)
            row=dict(id=uid,voice='mms:deu',engine='mms-de',split='test',phrase=phrase,group=k,file=file);rows.append(row)
            if dst.exists():continue
            torch.manual_seed(i*171+len(k));m.speaking_rate=rng.uniform(.85,1.20)
            with torch.inference_mode():x=m(**tok(phrase.lower(),return_tensors='pt')).waveform[0].numpy()
            sf.write(dst,x,m.config.sampling_rate)
    (ROOT/'corpus/mms.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(len(rows))
if __name__=='__main__':main()
