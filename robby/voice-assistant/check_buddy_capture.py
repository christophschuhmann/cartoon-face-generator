import asyncio,subprocess,numpy as np,httpx
from pathlib import Path
from types import SimpleNamespace
from buddy_wake import BuddySession
P=Path('/mnt/nvme/moss-15-v2/buddy-test')
def audio(n):
 x=subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(P/(n+'.wav')),'-ar','16000','-ac','1','-f','f32le','pipe:1'],capture_output=True,check=True).stdout
 return np.r_[np.frombuffer(x,dtype='<f4'),np.zeros(16000,np.float32)]
class ASR:
 async def transcribe(self,model,a):
  async with httpx.AsyncClient(timeout=30,trust_env=False) as h:
   r=await h.post('http://127.0.0.1:8822/transcribe/parakeet_ultra',content=np.asarray(a,dtype='<f4').tobytes());r.raise_for_status();o=r.json();print('SYNTHETIC ASR',repr(o['text']),flush=True);return o
class WS:
 closed=False
 async def send_json(self,v):print('EVENT',v.get('type'),v.get('state'),v.get('reason'),flush=True)
async def run():
 ss=SimpleNamespace(admission_epoch=0,effective_final_model=lambda:'parakeet_ultra',asr=ASR(),queue=asyncio.Queue())
 c=SimpleNamespace(sentence_stream=ss,input_samples=0,speaking=False,ws=WS());b=BuddySession(c)
 for name in ('hey','request','stop'):
  for chunk in np.array_split(audio(name),max(1,len(audio(name))//320)):
   c.input_samples+=len(chunk);await b.receive(chunk);await asyncio.sleep(.02)
 await asyncio.sleep(3);await b.close()
asyncio.run(run())
