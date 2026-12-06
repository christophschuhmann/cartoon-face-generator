"""Generate positive and negative German takes with disjoint fixed Humaneness references."""
import asyncio, json,base64,os,random,sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import aiohttp
from generate_piper import PHRASES, ROOT

REFS={'train':['emolia_c0542','k395_age3_bg1','emolia_c1699','anime_088','emolia_c2570','k10_age3_bg1'],
      'val':['k325_age3_bg1','emolia_c1682'],'test':['k91_age5_bg0','mediathek_0184']}
async def run(extended=False):
    source='hvextra' if extended else 'hv'
    path=ROOT/f'corpus/{source}.jsonl'; randomizer=random.Random(67239 if extended else 9256)
    done={d['id'] for l in path.read_text().splitlines() if (d:=json.loads(l))} if path.exists() else set()
    styles=['clear casual address','soft but distinct conversational delivery','slightly questioning and curious','brisk and matter-of-fact','warmly calling to someone nearby','plain natural speaking voice']
    batches=[]
    for take in range(26 if extended else 7):
        for split,voices in REFS.items():
            if extended and split!='train':continue
            for voice in voices:
                groups=['hey','los','hey_conf','los_conf','hey','los','other','hey_conf','los_conf','hey','los','other']
                rows=[]
                for i,group in enumerate(groups):
                    phrase=randomizer.choice(PHRASES[group]);style=randomizer.choice(styles)
                    uid=f'{source}_{voice}_{take}_{i}';file=f'corpus/{source}/{uid}.flac'
                    row=dict(id=uid,voice='hv:'+voice,engine='humaneness-small-1.1-alpha-rl',split=split,group=group,phrase=phrase,style=style,file=file)
                    if uid not in done:rows.append(row)
                if rows:batches.append((voice,take,rows))
    async with aiohttp.ClientSession() as c:
        for voice,take,rows in batches:
            for start in range(0,len(rows),6):
                chunk=rows[start:start+6]
                for retry in range(3):
                    try:
                        async with c.ws_connect('http://127.0.0.1:8792/api/live-speech',max_msg_size=8_000_000) as ws:
                            await ws.send_json(dict(type='start',model='small_rl',voice_profile=voice,seed=(69103 if extended else 13613)+take*501+start+retry,temperature=.85,max_active=3))
                            hello=await asyncio.wait_for(ws.receive_json(),60)
                            if hello.get('event')!='ready':raise RuntimeError(str(hello.get('event')))
                            waves={row['id']:[] for row in chunk};items={row['id']:row for row in chunk}
                            for i,row in enumerate(chunk):
                                await ws.send_json(dict(type='submit',id=row['id'],order=i,language='de',seconds=1.2,
                                    message=f"GENERAL: One person, in German, {row['style']}. Say exactly the words once.\nSCRIPT:\n{row['phrase']}.",
                                    first=10,chunk=10,max_frames=28,align=False))
                            await ws.send_json({'type':'finish'})
                            while True:
                                ev=await asyncio.wait_for(ws.receive_json(),75);tag=ev.get('event')
                                if tag=='audio_chunk':waves[ev['id']].append(np.frombuffer(base64.b64decode(ev['pcm_f32']),'<f4'))
                                if tag=='error':raise ValueError(ev.get('message'))
                                if tag=='session_done':break
                            for uid,parts in waves.items():
                                if not parts:continue
                                row=items[uid];dst=ROOT/row['file'];dst.parent.mkdir(parents=True,exist_ok=True)
                                sf.write(dst,resample_poly(np.concatenate(parts),1,3),16000)
                                with path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                        break
                    except Exception as exc:
                        print('retry',voice,take,start,type(exc).__name__,str(exc)[:65],flush=True);await asyncio.sleep(3)
                        if retry==2:raise
                print('generated',voice,take,start,flush=True)
if __name__=='__main__':asyncio.run(run('--extra' in sys.argv))
