"""Public relay smoke: two synthetic coloured reference cards, no personal data."""
import argparse,asyncio,base64,io,json,wave,struct
from urllib.parse import urlsplit
import aiohttp
from PIL import Image,ImageDraw

def jpeg(color,pattern):
    im=Image.new('RGB',(180,120),color)
    pen=ImageDraw.Draw(im);pen.text((10,20),pattern,fill='black')
    out=io.BytesIO();im.save(out,'JPEG');return base64.b64encode(out.getvalue()).decode()

def reference(label,color):
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setparams((1,2,16000,0,'NONE',''));w.writeframes(bytes(3*32000))
    return {'name':label,'photo':jpeg(color,label),'wav':base64.b64encode(f.getvalue()).decode()}

async def run(url):
    origin=urlsplit(url);base='https://'+origin.netloc
    async with aiohttp.ClientSession() as c,c.ws_connect(url,origin=base) as ws:
        await ws.send_json({'type':'memory_init','enabled':False,'route':'live',
            'companion':{'adopt':True,'profiles':True,'camera':True},
            'references':[reference('Lina','red'),reference('Pia','blue')]})
        async with asyncio.timeout(35):
            async for m in ws:
                if m.type==aiohttp.WSMsgType.TEXT:
                    s=json.loads(m.data)
                    if s['type']=='error':raise RuntimeError(s['text'])
                    if s['type']=='live_ready':break
            # Reproduce camera cadence while a continuous microphone supplies the
            # Live API's media clock. A real device does not emit a single still.
            for _ in range(3):
                await ws.send_str('camera-frame:'+jpeg('lime','LIVE'))
                for _ in range(10):
                    await ws.send_bytes(struct.pack('<ii',0,-1)+bytes(3200))
                    await asyncio.sleep(.103)
            await ws.send_str('text:Das sind Farbkarten als Test. Zu welchem gespeicherten Namen gehört die blaue Karte, und welche Farbe siehst du jetzt live? Antworte mit Namen und Farbe.')
            text='';pcm=0
            async for m in ws:
                if m.type==aiohttp.WSMsgType.BINARY:pcm+=len(m.data)-4;continue
                if m.type!=aiohttp.WSMsgType.TEXT:break
                s=json.loads(m.data)
                if s['type']=='action':await ws.send_str('action-result:'+json.dumps({'id':s['id'],'scheduled':True}))
                if s['type']=='transcript' and s['role']=='robby':text+=s['text']
                if s['type']=='error':raise RuntimeError(s['text'])
                if s['type']=='turn_done':break
            print('Reference and live video:',text,'PCM bytes',pcm,flush=True)
            assert 'pia' in text.lower() and any(word in text.lower() for word in ('grün','green')) and pcm
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('url');asyncio.run(run(p.parse_args().url))
