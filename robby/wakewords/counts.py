"""Count original takes once, before augmentation, and check identity/recording splits."""
import json
from collections import Counter
from features import ROOT,manifest

def main():
    voices={k:set() for k in ('train','val','test')};ids={k:set() for k in voices};result={};groups={k:Counter() for k in voices}
    for source in ('native','context','hv','hvextra','accent','silero','phonetic'):
        rows=manifest(ROOT/f'corpus/{source}.jsonl');total=len(rows)
        if source in ('hv','hvextra','accent','silero'):
            ok={r['id'] for r in manifest(ROOT/f'reports/{source}-asr.jsonl') if r['accepted']}
            rows=[r for r in rows if r['id'] in ok]
        result[source]={'rendered':total,'admitted':len(rows)}
        for r in rows:
            split=r['split'];groups[split][r['group']]+=1;voices[split].add(r['voice']);ids[split].add(r['id'])
    for a,b in [('train','val'),('val','test'),('train','test')]:
        assert not voices[a]&voices[b] and not ids[a]&ids[b],(a,b)
    result['splits']={k:{'voices':len(voices[k]),'takes':sum(groups[k].values()),'groups':dict(groups[k])} for k in groups}
    result['sound_sources']={}
    for p in (ROOT/'corpus/background').glob('*.jsonl'):
        rows=manifest(p);result['sound_sources'][p.stem]={'recordings':len(rows),'seconds':sum(r['duration'] for r in rows)}
    (ROOT/'reports/corpus.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
