"""Release smoke test. Use a five-second WAV of one consenting test speaker."""
import argparse,asyncio
from pathlib import Path
from playwright.async_api import async_playwright

async def run(url,wav):
 async with async_playwright() as pw:
  b=await pw.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox','--autoplay-policy=no-user-gesture-required','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream','--use-file-for-fake-audio-capture='+str(Path(wav).resolve())])
  try:
   ctx=await b.new_context(permissions=['microphone','camera'])
   page=await ctx.new_page();errors=[]
   page.on('pageerror',lambda e: errors.append(str(e)))
   await page.goto(url)
   mobile='/mobile/' in url
   async def settings():
    if mobile:
     await page.locator('#speak:enabled').wait_for();await page.locator('#settings').click()
    await page.get_by_text('Adopt Me · Kamera und Personen',exact=True).click()
   await settings()
   await page.locator('[data-comp=adopt]').uncheck()
   await page.locator('[data-comp=profiles]').check()
   await page.locator('[data-comp=new]').click();await page.get_by_role('button',name='Aufnehmen',exact=True).click()
   await page.get_by_role('heading',name='Meine Vorstellung').wait_for(timeout=25000)
   await page.wait_for_function("document.querySelector('.comp-review audio')?.readyState>=2",timeout=10000)
   await page.locator('.comp-review input[maxlength]').fill('Lina')
   await page.locator('.comp-review input[type=checkbox]').check()
   assert (await page.locator('.comp-review img').get_attribute('src')).startswith('data:image/jpeg;base64,')
   await page.get_by_role('button',name='Meine Referenz speichern').click()
   await page.get_by_text('Lina · Stimme und Foto',exact=False).wait_for(timeout=45000)
   await page.reload();await settings()
   assert not await page.locator('[data-comp=adopt]').is_checked()
   assert 'Lina' in await page.locator('[data-comp=people]').inner_text()
   page.once('dialog',lambda dialog:dialog.accept())
   await page.get_by_role('button',name='Entfernen').click()
   await page.get_by_text('Lina · Stimme und Foto',exact=False).wait_for(state='detached')
   assert not errors,errors
   print('PASS',url,'voice enrollment, photo opt-in, persistence, deletion; JS errors:',errors)
  finally:await b.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('url');p.add_argument('wav');a=p.parse_args();asyncio.run(run(a.url,a.wav))
