"""Feed a WAV self-introduction to the real mobile Gemini session via Chrome's microphone."""
import argparse,asyncio
from pathlib import Path
from playwright.async_api import async_playwright

async def run(url,wav,name,mode):
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox',
    '--autoplay-policy=no-user-gesture-required','--use-fake-device-for-media-stream',
    '--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+str(Path(wav).resolve())])
  try:
   c=await b.new_context(permissions=['microphone']);p=await c.new_page()
   errors=[];p.on('pageerror',lambda e:(errors.append(str(e)),print('Page error:',e,flush=True)))
   await p.goto(url);await p.locator('#speak:enabled').wait_for();await p.locator('#settings').click()
   await p.get_by_text('Adopt Me · Kamera und Personen',exact=True).click()
   await p.locator('[data-comp=adopt]').check()
   await p.locator('[data-comp=camera]').uncheck();await p.locator('[data-comp=gaze]').uncheck()
   # Profiles must become effective solely by enabling adoption.
   assert await p.locator('[data-comp=profiles]').is_checked()
   await p.locator('input[value='+mode+']').check();await p.locator('#memory').uncheck()
   await p.locator('#save').click();await p.locator('#sheet').wait_for(state='hidden')
   if mode=='live':
    await p.locator('#speak').click()
   else:
    import wave
    with wave.open(str(wav),'rb') as recording:
     seconds=min(59,recording.getnframes()/recording.getframerate())
    await p.locator('#speak').focus();await p.keyboard.down('Space')
    await asyncio.sleep(seconds);await p.keyboard.up('Space')
   await p.wait_for_function("n=>document.querySelector('[data-comp=people]').textContent.includes(n)",arg=name,timeout=55000)
   assert await p.locator('.comp-review').count()==0
   data=await p.evaluate("""async n=>{const db=await new Promise(r=>{const q=indexedDB.open('robby.speaker.references');q.onsuccess=()=>r(q.result)});
    const row=await new Promise(r=>{const q=db.transaction('people').objectStore('people').get(n);q.onsuccess=()=>r(q.result)});db.close();
    return {name:row.name,hasAudio:!!row.wav,dimensions:row.embedding.length,photo:row.photo};}""",name)
   assert data==dict(name=name,hasAudio=True,dimensions=256,photo=None),data
   if mode=='live':await p.locator('#speak').click()
   await p.reload();await p.locator('#speak:enabled').wait_for();await p.locator('#settings').click()
   await p.wait_for_function("n=>document.querySelector('[data-comp=people]').textContent.includes(n)",arg=name)
   assert name in await p.locator('[data-comp=people]').text_content()
   assert not errors,errors
   print('PASS automatic enrollment, no review, persisted after reload',data)
  finally:await b.close()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('url');a.add_argument('wav');a.add_argument('name');a.add_argument('--mode',choices=('live','hold'),default='live');args=a.parse_args()
 asyncio.run(run(args.url,args.wav,args.name,args.mode))
