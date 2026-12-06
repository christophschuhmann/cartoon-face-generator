"""Exercise real face-following with a supplied frontal portrait on both sides of a frame."""
import argparse,asyncio,base64
from pathlib import Path
from playwright.async_api import async_playwright
async def run(url,portrait):
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--autoplay-policy=no-user-gesture-required','--enable-unsafe-swiftshader'])
  p=await b.new_page();p.on('console',lambda m:print(m.text[:210],flush=True) if m.type in ('warning','error') else None)
  await p.goto(url)
  x=await p.evaluate("""async(data)=>{
    const {LocalGaze}=await import('/static/local-gaze.js');let err='';
    const g=new LocalGaze(m=>err=m);
    const c=document.createElement('canvas');c.width=400;c.height=280;
    const sc=c.getContext('2d'),im=new Image();im.src='data:image/jpeg;base64,'+data;await im.decode();
    let side=0;
    function frame(){sc.fillStyle='#eee';sc.fillRect(0,0,400,280);sc.drawImage(im,side,0,192,267);}
    frame();const it=setInterval(frame,100),v=document.createElement('video');v.muted=true;
    const stream=c.captureStream(10);v.srcObject=stream;await v.play();await g.start(v);
    async function read(sign){for(let i=0;i<80;i++){await new Promise(r=>setTimeout(r,150));const val=g.tracker.read();if(err||val?.pan*sign>4)return {val,err};}return {val:g.tracker.read(),err};}
    const left=await read(1);side=208;const right=await read(-1);
    g.stop();clearInterval(it);stream.getTracks().forEach(t=>t.stop());return {left,right,stopped:g.tracker.read()};
  }""",base64.b64encode(Path(portrait).read_bytes()).decode())
  print(x,flush=True);await b.close()
  assert x['left']['val']['pan']>4 and x['right']['val']['pan']< -4 and x['stopped'] is None
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('url')
 parser.add_argument('portrait',help='JPEG containing a single frontal face')
 args=parser.parse_args()
 asyncio.run(run(args.url,args.portrait))
