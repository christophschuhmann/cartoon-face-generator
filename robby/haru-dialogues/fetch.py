"""Download the pinned mixed-precision release, resuming verified ranges.
Use a RAM disk for the largest shard on hosts with small individual drives."""
import os,hashlib,time,concurrent.futures as cf
from pathlib import Path
import requests
REPO='higurashi-ai/Haru-122B-A10B-Preview-GGUF'
REV='97aac210069b78574ab89e7be5c2f31525f4274b'
BASE=Path(__file__).parent.resolve()
DEST=BASE/'weights'
RAM=Path(os.environ.get('HARU_FIRST_SHARD_DIR','/dev/shm/haru122-97aac210'))
RAM.mkdir(parents=True,exist_ok=True,mode=0o700)
BLOCK=64*1024**2
def fetch(meta):
    name=meta['path']; size=meta['size']; expected=meta.get('lfs',{}).get('oid');url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    dst=DEST/name;dst.parent.mkdir(parents=True,exist_ok=True)
    file=RAM/dst.name if '00001-of-' in name else dst
    if file.exists() and file.stat().st_size==size:
        if file!=dst and not dst.is_symlink():dst.symlink_to(file)
        return
    part=file.with_suffix(file.suffix+'.part');progress=part.with_suffix('.chunks')
    done=set(map(int,progress.read_text().split())) if progress.exists() and part.exists() else set()
    fd=os.open(part,os.O_CREAT|os.O_RDWR,0o600)
    os.ftruncate(fd,size)
    def chunk(i):
        start=i*BLOCK;end=min(size,start+BLOCK)-1
        for attempt in range(5):
            try:
                with requests.get(url,params={'range_start':start},headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(15,80)) as r:
                    r.raise_for_status()
                    if size>BLOCK and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/')):raise ValueError('bad range')
                    ptr=start
                    for b in r.iter_content(2**20):
                        if ptr+len(b)>end+1:raise ValueError('too much data')
                        if os.pwrite(fd,b,ptr)!=len(b):raise OSError('short write')
                        ptr+=len(b)
                    if ptr!=end+1:raise ValueError('short read')
                return i
            except Exception:
                if attempt==4:raise
                time.sleep(2**attempt)
    with cf.ThreadPoolExecutor(int(os.environ.get("HARU_DOWNLOAD_WORKERS","36"))) as pool,progress.open('a') as log:
        ids=[i for i in range((size+BLOCK-1)//BLOCK) if i not in done]
        for j in cf.as_completed([pool.submit(chunk,i) for i in ids]):
            i=j.result();log.write(str(i)+'\n');log.flush();done.add(i)
            if len(done)%80==0:print(name,len(done)*BLOCK/1e9,'GB',flush=True)
    os.close(fd)
    if expected:
        with part.open('rb') as f:
            h=hashlib.sha256()
            for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
        if h.hexdigest()!=expected:
            progress.unlink(missing_ok=True)
            raise ValueError('hash mismatch '+name+'; retry to redownload all ranges')
    part.rename(file);progress.unlink()
    if file!=dst and not dst.is_symlink():dst.symlink_to(file)
    print('ready',name,flush=True)
def main():
    for sub in ['', '/IQ2_S-IQ4_XS']:
        entries=requests.get(f'https://huggingface.co/api/models/{REPO}/tree/{REV}'+sub).json()
        for e in entries:
            if e['type']=='file' and (sub or e['path'] in ('codec.safetensors','config.json','tokenizer.json','tokenizer_config.json','LICENSE','LICENSE-MIT')):fetch(e)
if __name__=='__main__':main()
