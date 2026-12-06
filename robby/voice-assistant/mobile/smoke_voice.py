"""Submit one real spoken WAV to each configured mobile route. No credentials in output."""
import argparse, asyncio, json, struct, time
from urllib.parse import urlsplit
import aiohttp, subprocess

async def run(base, route, wav):
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',wav,'-ar','16000','-ac','1','-f','s16le','-'])
    origin = urlsplit(base)
    async with aiohttp.ClientSession() as session, session.ws_connect(base+'/desk-robot/mobile/ws?mode=buddy',
            origin=f'{origin.scheme}://{origin.netloc}') as ws:
        await ws.send_json(dict(type='memory_init',enabled=False,route=route))
        async with asyncio.timeout(90):
            first = await ws.receive_json()
            assert first['type']=='live_ready', first
            await ws.send_str('buddy:browser:begin')
            for pos in range(0,len(raw),12800):
                await ws.send_bytes(bytes(8)+raw[pos:pos+12800])
            await ws.send_str('buddy:browser:go')
            started = time.monotonic()
            audio = packets = 0
            latency = None
            heard = said = ''
            actions = []
            async for msg in ws:
                if msg.type==aiohttp.WSMsgType.BINARY:
                    audio += len(msg.data)-4
                    packets += 1
                    if latency is None:latency = round(time.monotonic()-started,2)
                    continue
                m=msg.json()
                if m['type']=='action':
                    actions.extend(s['kind'] for s in m['steps'])
                    await ws.send_str('action-result:'+json.dumps(dict(id=m['id'],scheduled=True)))
                if m['type']=='transcript':
                    if m['role']=='user':heard+=m['text']
                    else:said+=m['text']
                if m['type']=='error':raise RuntimeError(m['text'])
                if m['type']=='turn_done':break
            assert audio and heard.strip() and said.strip(), (audio,heard,said)
            print(json.dumps(dict(route=route,first_pcm_s=latency,audio_s=round(audio/48000,2),packets=packets,
                                  heard=heard,reply=said,actions=actions),ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('wav');p.add_argument('--base',default='http://127.0.0.1:8793')
    p.add_argument('--routes',nargs='+',default=['live','google','router'])
    args=p.parse_args()
    for route in args.routes:asyncio.run(run(args.base,route,args.wav))
