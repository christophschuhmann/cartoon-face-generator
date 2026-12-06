"""Fresh negative recordings for the replication panel; exclude all prior recording IDs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,io,tarfile,json
from urllib.request import urlopen
from backgrounds import ROOT,BASE,ESC,FLEURS,urlbytes,save
from features import manifest
def main():
    seen={r['id'] for p in (ROOT/'corpus/background').glob('*.jsonl') for r in manifest(p)}
    meta=list(csv.DictReader(io.StringIO(urlbytes(ESC+'meta/esc50.csv').decode())))
    def fetch(r):
        fname=r['filename'];return save(dict(id='esc-'+fname[:-4],engine='esc50',category=r['category'],group='ambient',split='test',
            file=f'corpus/fresh-background/esc-{fname[:-4]}.flac'),urlbytes(ESC+'audio/'+fname))
    esc=[r for r in meta if r['fold']=='5' and 'esc-'+r['filename'][:-4] not in seen]
    with ThreadPoolExecutor(12) as pool:rows=list(pool.map(fetch,esc))
    names={r[1]:r[2] for r in csv.reader(io.StringIO(urlbytes(FLEURS+'test.tsv').decode()),delimiter='\t') if len(r)>=3}
    with urlopen(FLEURS+'audio/test.tar.gz',timeout=120) as raw,tarfile.open(fileobj=raw,mode='r|gz') as archive:
        n=0
        for member in archive:
            name=Path(member.name).name;rid='fleurs-'+name[:-4]
            if not member.isfile() or name not in names or rid in seen:continue
            if any(w in names[name].lower() for w in ('robby','robbie','robbi','los bitte','los, bitte')):continue
            rows.append(save(dict(id=rid,engine='fleurs',category='German read speech',group='ordinary',split='test',phrase=names[name],
                file=f'corpus/fresh-background/de-{name[:-4]}.flac'),archive.extractfile(member).read()))
            n+=1
            if n==240:break
    path=ROOT/'corpus/freshbg.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    print(len(rows),sum(r['duration'] for r in rows)/3600,flush=True)
if __name__=='__main__':main()
