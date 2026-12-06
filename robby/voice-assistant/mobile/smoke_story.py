"""Check spoken name and story recall across two real Gemini Live sessions.
Use a fresh synthetic identity on every run and reset its private workspace afterwards.
"""
import argparse
import aiohttp,asyncio,secrets,json
async def main(base):
  async with aiohttp.ClientSession() as c:
    cap=secrets.token_hex(32)
    async def turn(ws,question):
      await ws.send_str('text:'+question)
      out='';pcm=0
      async with asyncio.timeout(45):
        async for message in ws:
          if message.type==aiohttp.WSMsgType.BINARY:
            pcm+=len(message.data)-4; continue
          data=message.json()
          if data['type']=='action': await ws.send_str('action-result:'+json.dumps({'id':data['id'],'scheduled':True}))
          if data['type']=='transcript' and data['role']=='robby':out+=data['text']
          if data['type']=='error':raise RuntimeError(data['text'])
          if data['type']=='turn_done':break
      assert pcm and out
      print('Response:',out,'audio seconds',round(pcm/48000,1),flush=True)
      return out
    async def talk(text):
      async with c.ws_connect(base+'/desk-robot/mobile/ws?mode=open',origin=base) as ws:
        await ws.send_json(dict(type='memory_init',route='live',enabled=True,capability=cap))
        async with asyncio.timeout(20):
          while (await ws.receive_json()).get('type')!='live_ready':pass
        return await turn(ws,text)
    try:
      await talk('Ich bin Tom. Meine Schwester Nora hat mir als Kind gezeigt, wie man ein Kanu repariert.')
      out=await talk('Wie hieß meine Schwester, und was hat sie mir beigebracht?')
      assert 'nora' in out.lower() and any(x in out.lower() for x in ('kanu','boot','repar')),out
    finally:
      async with c.post(base+'/desk-robot/api/memory',headers={'Origin':base},json={'capability':cap,'action':'reset'}) as r:
        assert r.status==200
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',default='http://127.0.0.1:8793')
    asyncio.run(main(parser.parse_args().base.rstrip('/')))
