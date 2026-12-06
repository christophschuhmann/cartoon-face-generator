import time,io,json
from pathlib import Path
import httpx,numpy as np,soundfile as sf
root=Path('/mnt/nvme/moss-15-v2/buddy-test')
with httpx.Client(base_url='http://127.0.0.1:8792',timeout=30,trust_env=False) as c:
 deadline=time.monotonic()+600
 while time.monotonic()<deadline:
  try:
   s=c.get('/api/state').json()
   if s.get('ready') and not s.get('busy'):break
  except Exception:pass
  time.sleep(2)
 else:raise TimeoutError('TTS did not become idle')
 for name in ('go','go-bunny','stop'):
  parts=[]
  for f in ('request',name):
   a,sr=sf.read(root/(f+'.wav'),dtype='float32');parts.extend([a,np.zeros(int(sr*.15),np.float32)])
  x=np.concatenate(parts);buf=io.BytesIO();sf.write(buf,x,sr,format='WAV')
  t=time.perf_counter();r=c.post('/api/asr',content=buf.getvalue());print(json.dumps({'fixture':name,'status':r.status_code,'elapsed_ms':round((time.perf_counter()-t)*1000),'result':r.text[:300]}),flush=True)
