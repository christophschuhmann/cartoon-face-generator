"""Private local LFM3 audio/video analysis service. No recordings are retained."""
import asyncio,base64,contextlib,json,os,tempfile,time,sys
from pathlib import Path
from aiohttp import web
ROOT=Path(__file__).resolve().parent
LIMIT=24*1024*1024;MAX_DURATION=30
lock=asyncio.Lock();workers={};status={'ready':False,'error':None}
async def start_worker(mode,gpu):
 env={**os.environ,'PYTHONPATH':os.environ.get('LFM3_PYTHONPATH','/mnt/nvme/moss-15-v2/lfm3-env'),'HF_HOME':os.environ.get('HF_HOME','/mnt/nvme/moss-15-v2/.cache/lfm3'),'HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1'}
 if mode=='audio':
  env['PYTHONPATH']=os.getenv('MOSS_AUDIO_PYTHONPATH','/mnt/nvme/moss-15-v2/moss-audio-env:/mnt/nvme/uvp/MOSS-Audio')
  env['MOSS_AUDIO_MODEL_PATH']=os.getenv('MOSS_AUDIO_MODEL_PATH','/mnt/nvme/moss-15-v2/.cache/moss-audio/hub/models--OpenMOSS-Team--MOSS-Audio-4B-Instruct/snapshots/3d06de33e750be89cf13630274d90fcee81d128f')
  args=[str(ROOT/'moss_audio_worker.py'),str(gpu)]
 else:args=[str(ROOT/'lfm3_worker.py'),mode,str(gpu)]
 p=await asyncio.create_subprocess_exec(sys.executable,*args,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=None,env=env,limit=1024*1024)
 try:
  ready=await asyncio.wait_for(p.stdout.readline(),90);info=json.loads(ready)
  if not info.get('ready'):raise RuntimeError(mode+' model did not start')
 except BaseException:
  if p.returncode is None:p.kill()
  await p.wait()
  raise
 workers[mode]=p;return info
async def startup(app):
 # Optional lab models are resident after use, and reload on demand after the
 # decision lab has borrowed their GPU slot. The conversation server is separate.
 status.update(ready=True,models=[],models_offloaded=True)

async def ensure_workers(options):
 info=[]
 for mode,gpu in [('audio',int(os.getenv('MOSS_AUDIO_GPU','0'))),('video',int(os.getenv('LFM3_VIDEO_GPU','0')))]:
  if options[mode] and (mode not in workers or workers[mode].returncode is not None):info.append(await start_worker(mode,gpu))
 if info:status['models']=info
 status.update(ready=True,error=None,models_offloaded=False)

async def offload_optional(request):
 if lock.locked():raise web.HTTPConflict(text='Audio/video lab is busy')
 async with lock:
  await cleanup(None);workers.clear();status.update(ready=True,models_offloaded=True)
 return web.json_response({'offloaded':True})

@web.middleware
async def optional_gpu_lease(request,handler):
 if request.path!='/analyze':return await handler(request)
 from optional_lab_gpu import Lease,OptionalLabBusy
 import aiohttp
 try:lease=Lease().acquire()
 except OptionalLabBusy as exc:raise web.HTTPConflict(text=str(exc))
 try:
  # Loopback only. The decision server refuses offload during active inference.
  try:
   async with aiohttp.ClientSession() as session:
    async with session.post('http://127.0.0.1:8815/internal/offload',timeout=aiohttp.ClientTimeout(total=30)) as r:
     if r.status!=200:raise web.HTTPConflict(text='Decision lab is busy; retry shortly')
  except aiohttp.ClientConnectorError:pass
  return await handler(request)
 finally:lease.release()
async def cleanup(app):
 for p in workers.values():
  if p.returncode is None:p.terminate()
 for p in workers.values():
  with contextlib.suppress(Exception):await asyncio.wait_for(p.wait(),5)
async def cmd(*args):
 p=await asyncio.create_subprocess_exec(*args,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
 try:out,err=await asyncio.wait_for(p.communicate(),20)
 except asyncio.TimeoutError:p.kill();await p.wait();raise ValueError('Media decoding timed out')
 if p.returncode:raise ValueError('Unsupported or invalid media')
 return out
async def worker(mode,path,previous,duration,context):
 p=workers[mode]
 if p.returncode is not None:raise RuntimeError(mode+' model stopped')
 p.stdin.write((json.dumps({'path':str(path),'previous':previous,'duration_s':duration,'context':context},ensure_ascii=False)+'\n').encode());await p.stdin.drain()
 # An abandoned JSONL response must never be consumed by the next recording.
 try:
  response=await asyncio.wait_for(p.stdout.readline(),600 if os.getenv('ROBBY_LAB_CPU')=='1' else 120)
 except (TimeoutError,asyncio.CancelledError):
  if p.returncode is None:p.kill()
  await p.wait()
  workers.pop(mode,None)
  raise
 if not response:raise RuntimeError(mode+' model disconnected')
 d=json.loads(response)
 if not d.get('ok'):raise RuntimeError(mode+' model error: '+d.get('error','unknown'))
 return d['result']
async def get_status(request):
 return web.json_response({**status,'primary_device':'CPU' if os.getenv('ROBBY_LAB_CPU')=='1' else 'GPU','omni_ready':False,'busy':lock.locked(),'max_duration_s':MAX_DURATION,'max_upload_mb':LIMIT//1024//1024})
async def analyze(request):
 if not status['ready']:raise web.HTTPServiceUnavailable(text='Models are not ready')
 if lock.locked():raise web.HTTPConflict(text='Another analysis is running; please retry')
 async with lock:
  with tempfile.TemporaryDirectory(prefix='lfm3-',dir=ROOT/'.runtime') as tmp:
   tmp=Path(tmp);upload=tmp/'input.webm';size=0;window=3.;stride=1.;capability=None;recent=[];use_context=False;separator='off';two_speakers=False
   options={'audio':True,'video':True,'sound_caption':True,'ears':True,'asr':True,'minicpm':False,'salmon':False}
   try:
    reader=await request.multipart()
    async for part in reader:
     if part.name=='media':
      with upload.open('wb') as f:
       while True:
        chunk=await part.read_chunk(65536)
        if not chunk:break
        size+=len(chunk)
        if size>LIMIT:raise web.HTTPRequestEntityTooLarge(max_size=LIMIT,actual_size=size)
        f.write(chunk)
     elif part.name in ('window','stride'):
      raw=await part.text()
      if len(raw)>20:raise ValueError('Invalid window setting')
      if part.name=='window':window=float(raw)
      else:stride=float(raw)
     elif part.name=='separator':
      separator=await part.text()
      if separator not in ('off','tuss','bandit'):raise ValueError('Invalid separator')
     elif part.name=='two_speakers':two_speakers=(await part.text())=='true'
     elif part.name=='model_options':
      raw=await part.read_chunk(2048)
      if await part.read_chunk(1):raise ValueError('Model options too large')
      selected=json.loads(raw.decode('utf-8'))
      if not isinstance(selected,dict) or set(selected)-set(options) or any(type(v) is not bool for v in selected.values()):raise ValueError('Invalid model options')
      options.update(selected)
     elif part.name in ('context_enabled','memory_capability','recent_context'):
      raw=await part.read_chunk(8192)
      if await part.read_chunk(1):raise ValueError('Context field is too large')
      value=raw.decode('utf-8')
      if part.name=='context_enabled':use_context=value=='true'
      elif part.name=='memory_capability':capability=value
      else:recent=json.loads(value)
    if not upload.exists() or size==0:raise ValueError('A recording is required')
    if not 2<=window<=5 or not .5<=stride<=3 or stride>window:raise ValueError('Invalid window or stride')
    # MediaRecorder WebM commonly omits duration; remuxing writes a finite
    # container duration without transcoding or retaining the recording.
    normalized=tmp/'normalized.mkv'
    await cmd('ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(upload),'-map','0:v:0','-map','0:a:0','-c','copy',str(normalized))
    out=await cmd('ffprobe','-v','error','-show_entries','format=duration:stream=codec_type','-of','json',str(normalized));meta=json.loads(out)
    duration=float(meta['format']['duration']);types={s['codec_type'] for s in meta['streams']}
    if not 0<duration<=MAX_DURATION+.25:raise ValueError('Recording must be between 0 and 30 seconds')
    if not {'audio','video'}<=types:raise ValueError('The recording must contain audio and video')
    starts=[];t=0.
    while t+window<=duration+.05:
     starts.append(round(t,3));t+=stride
    if not starts:starts=[0.]
    if len(starts)>60:raise ValueError('Too many windows')
    from lfm3_context import build_context
    context,context_meta=await asyncio.to_thread(build_context,capability,recent) if use_context else ({},{'memory_used':False,'recent_turns':0,'conservative_token_bound':0})
    async def process(mode):
     previous=[];results=[]
     for index,start in enumerate(starts):
      length=min(window,duration-start);path=tmp/(mode+str(index)+('.wav' if mode=='audio' else '.mp4'))
      base=['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(start),'-i',str(normalized),'-t',str(length)]
      if mode=='audio':args=base+['-vn','-ac','1','-ar','16000',str(path)]
      else:args=base+['-an','-vf','fps=5,scale=320:240:force_original_aspect_ratio=decrease','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',str(path)]
      await cmd(*args);result=await worker(mode,path,previous,length,context)
      if mode=='video' and result['parse_ok']:
       from lfm3_timeline import normalize_timeline
       result['annotation']=normalize_timeline(result['annotation'],start,length)
      elif mode=='audio' and result['parse_ok']:
       from lfm3_timeline import normalize_scores
       result['annotation']=normalize_scores(result['annotation'])
      if result['parse_ok']:
       from lfm3_context import flag_context_echo
       result['annotation']=flag_context_echo(result['annotation'],context)
      observation=result['annotation'] if result['parse_ok'] else {'unstructured':result['raw_text']}
      # Prior events have their own window-relative clock; label their window
      # explicitly so their times cannot be mistaken for the current window.
      previous.append({'window_start_s':round(start,3),'window_end_s':round(start+length,3),'observations':observation} if mode=='video' else observation)
      results.append(result);path.unlink(missing_ok=True)
     return results
    await ensure_workers(options)
    started=time.perf_counter()
    # A seekable MP4 is returned to the same browser for its window players;
    # MediaRecorder WebM often has infinite duration and cannot be sought.
    async def playback():
     out=tmp/'playback.mp4'
     await cmd('ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(normalized),'-vf','scale=320:240:force_original_aspect_ratio=decrease','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-c:a','aac','-max_muxing_queue_size','4096','-movflags','+faststart',str(out))
     return base64.b64encode(out.read_bytes()).decode('ascii')
    async def stems():
     if separator=='off':return {'status':'disabled','windows':[]}
     from stem_lab import analyze as analyze_stems
     try:return await analyze_stems(normalized,tmp,starts,min(window,duration),separator,two_speakers,cmd,options)
     except Exception as e:
      reason='GPU memory unavailable; try again when fewer models are active.' if 'out of memory' in str(e).lower() else type(e).__name__+': '+str(e)[:180]
      return {'status':'error','error':reason,'windows':[]}
    # With shared GPUs, a second CUDA context plus concurrent video decoding can
    # exhaust VRAM. Finish the original analyses first, temporarily release the
    # video worker for GPU TUSS, then restore it before completing the request.
    serial_gpu_tuss=separator=='tuss' and 'video' in workers and os.getenv('ROBBY_LAB_CPU')!='1' and os.getenv('ROBO_TUSS_DEVICE','cuda:0')==f"cuda:{int(os.getenv('LFM3_VIDEO_GPU','0'))}"
    async def selected(mode):
     return await process(mode) if options[mode] else [None for _ in starts]
    async def av_models():
     result={}
     # Both models use GPU 1; request-scoped processes are loaded sequentially.
     for name in ('salmon','minicpm'):
      if not options[name]:result[name]={'status':'disabled','windows':[]};continue
      started_one=time.perf_counter()
      try:
       if name=='salmon':from salmon_av_lab import analyze as run_av
       else:from minicpm_av_lab import analyze as run_av
       result[name]=await run_av(normalized,tmp,starts,min(window,duration),context,cmd)
      except Exception as e:
       reason='GPU memory unavailable; try again when fewer models are active.' if 'out of memory' in str(e).lower() else type(e).__name__+': '+str(e)[:180]
       result[name]={'status':'error','error':reason,'total_ms':round((time.perf_counter()-started_one)*1000,1),'windows':[]}
     return result
    coros=(selected('audio'),selected('video'),playback(),av_models()) if serial_gpu_tuss else (selected('audio'),selected('video'),playback(),stems(),av_models())
    tasks=[asyncio.create_task(coro) for coro in coros]
    try:
     values=await asyncio.gather(*tasks)
     if serial_gpu_tuss:
      audio,video,playable,omni_results=values;video_worker=workers.pop('video');status['ready']=False
      try:
       if video_worker.returncode is None:video_worker.terminate()
       try:await asyncio.wait_for(video_worker.wait(),10)
       except asyncio.TimeoutError:
        video_worker.kill();await video_worker.wait()
       stem_results=await stems()
      finally:
       try:
        info=await start_worker('video',int(os.getenv('LFM3_VIDEO_GPU','0')))
        status.update(ready=True,error=None,models=[*filter(lambda m:m.get("mode")!="video",status["models"]),info])
       except Exception as exc:status.update(ready=False,error='Video restart failed: '+type(exc).__name__)
     else:audio,video,playable,stem_results,omni_results=values
    except BaseException:
     for task in tasks:task.cancel()
     await asyncio.gather(*tasks,return_exceptions=True)
     raise
    return web.json_response({'duration_s':round(duration,3),'window_s':window,'stride_s':stride,'wall_ms':round((time.perf_counter()-started)*1000,1),'playback_mp4_base64':playable,'relevance_context':context_meta,'stem_analysis':stem_results,
      'model_options':options,'omni_analysis':omni_results,
      'segments':[{'start_s':s,'end_s':round(min(s+window,duration),3),'audio':a,'video':v} for s,a,v in zip(starts,audio,video)],
      'notes':['Models may hallucinate. Person IDs are approximate, not face recognition.','Visual event times are model estimates, not verified frame timestamps; samples are about 5 fps.','Previous two descriptions are supplied separately to each model; results may hallucinate.','Token/s includes prefill and decoding. Media is deleted when the request finishes.']})
   except web.HTTPException:raise
   except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:raise web.HTTPBadRequest(text=str(e)[:200])
   except Exception as e:raise web.HTTPBadGateway(text=type(e).__name__+': '+str(e)[:180])
if __name__=='__main__':
 (ROOT/'.runtime').mkdir(exist_ok=True)
 app=web.Application(client_max_size=LIMIT+1024*1024,middlewares=[optional_gpu_lease]);app.on_startup.append(startup);app.on_cleanup.append(cleanup)
 app.router.add_get('/status',get_status);app.router.add_post('/analyze',analyze)
 app.router.add_post('/internal/offload',offload_optional)
 web.run_app(app,host='127.0.0.1',port=8810,access_log=None)
