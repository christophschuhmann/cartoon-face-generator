import {Sweep,sectorCount} from './camera-circle-geometry.js?v=spatial-2';
import {requestSensors,watchPose} from './camera-circle-sensors.js';
import {loadSurvey,saveSurvey,saveFrame,forgetSurvey} from './camera-circle-store.js';
import {renderSurvey} from './camera-circle-view.js?v=spatial-2';
import {still} from './camera-caption-image.js?v=spatial-2';

const ui=id=>document.getElementById('circle-'+id);
const status=text=>ui('status').textContent=text;
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const names=Array.from({length:sectorCount},(_,i)=>{
  const label=document.createElement('span');label.textContent=i*30+'°';ui('sectors').append(label);return label;
});
export async function installCircle({video,readyCamera,frontFacing,selectedWords}){
  function openLinkedScan(){
    if(location.hash==='#circle-scan')document.getElementById('circle-scan').open=true;
  }
  openLinkedScan();window.addEventListener('hashchange',openLinkedScan);
  const lens=ui('preview');
  let capturing=null,analyzing=false,saved=null,stored=true,stopSensors=()=>{},loading=true;
  function controls(){
    const active=!!capturing;
    ui('start').disabled=loading || active || analyzing;
    ui('manual').disabled=loading || analyzing || (active && capturing.mode==='manual');
    ui('cancel').hidden=!active;ui('fov').disabled=active || analyzing;
    ui('next').hidden=capturing?.mode!=='manual';ui('next').disabled=!!capturing?.pending || !capturing?.ready;
    ui('retry').disabled=analyzing || active;ui('forget').disabled=analyzing || active;
    ui('manual').textContent=active && capturing.mode==='sensors'?'Restart with manual angles':'Manual angles';
  }
  function resetLive(){
    stopSensors();stopSensors=()=>{};
    ui('preview').pause();ui('preview').srcObject=null;ui('preview').hidden=true;
    capturing=null;controls();
  }
  function cancel(reason){
    if(!capturing)return;
    resetLive();names.forEach(n=>n.className='');ui('sensor').textContent='';
    status(reason || 'Scan cancelled. No scan photos were sent.');
  }
  function updateProgress(run,bearing){
    const count=run.frames.size;
    if(run.mode==='manual'){
      ui('next').textContent=count===12?'Back at 0° · analyze scan':'Capture '+count*30+'°';
      status(count===12?'Turn the final 30° to face your starting view and confirm.':
        (count?'Turn right to ':'Point the camera at your starting view, ')+count*30+'° and capture.');
    }else {
      const missing=names.map((_,i)=>i).filter(i=>!run.sweep.sectors.has(i));
      const instruction=count===12?'Return to 0° to analyze.':count>=9?'Missing '+missing.map(i=>i*30+'°').join(', ')+'.':'Turn slowly in either direction.';
      const text=count+' / 12 photos · facing '+(Math.round(bearing/5)*5%360)+'°. '+instruction;
      if(ui('status').textContent!==text)status(text);
    }
    if(run.mode==='manual')controls();
  }
  async function captureFrame(run,index,pose,bearing){
    if(run.pending || run.frames.has(index) || capturing!==run)return;
    run.pending=true;controls();
    try{
      if(lens.srcObject!==run.stream || !lens.videoWidth || !lens.videoHeight)throw Error('Camera changed. Start a new scan.');
      const width=lens.videoWidth,height=lens.videoHeight,at=new Date().toISOString();
      const mediaTime = run.presentedTime ?? lens.currentTime;
      const photo=await still(lens,width,height);
      if(capturing!==run)return;
      run.lastMediaTime=mediaTime;
      run.frames.set(index,{sector:index,bearing,video_time_s:mediaTime,pitch:pose.pitch,roll:pose.roll,compass_deg:pose.compassHeading,
        pose_source:pose.source,width,height,captured_at:at,photo});
      run.sweep.sectors.add(index);names[index].className='taken';
    }catch(e){if(capturing===run)cancel('Could not capture this view. '+e.message);}
    finally{run.pending=false;if(capturing===run)updateProgress(run,bearing);}
  }
  async function closeSweep(run){
    if(capturing!==run || run.pending || run.frames.size!==12)return;
    analyzing=true;resetLive();
    saved={created:run.created,words:run.words,language:run.language,spatialDomain:run.domain,mode:run.mode,fov:run.fov,frames:[...run.frames.values()].sort((a,b)=>a.sector-b.sector)};
    try{await saveSurvey(saved);stored=true;}catch{stored=false;}
    await analyzeMissing();
  }
  async function start(mode){
    if(loading || analyzing)return;
    if(capturing)cancel();
    const fov=ui('fov').valueAsNumber;
    if(!ui('fov').reportValidity() || !Number.isFinite(fov))return;
    const permission=mode==='sensors'?requestSensors():Promise.resolve([]);
    const run={mode,created:new Date().toISOString(),fov,language:document.getElementById('caption-language').value,domain:document.getElementById('spatial-domain').value,words:selectedWords(),sweep:new Sweep(),frames:new Map(),ready:false,pending:false};
    capturing=run;names.forEach(n=>n.className='');ui('sensor').textContent='';controls();status('Waiting for camera access…');
    try{
      await readyCamera();
      if(capturing!==run)return;
      const permissions=await permission;
      if(capturing!==run)return;
      if(!video.srcObject || video.readyState<2)throw Error('Enable the camera and try again.');
      run.stream=video.srcObject;ui('preview').srcObject=run.stream;
      lens.hidden=false;await lens.play();if(capturing!==run)return;
      run.ready=true;controls();
      if(mode==='manual'){ui('sensor').textContent='Manual bearings · keep the camera level and turn clockwise.';updateProgress(run,0);return;}
      status('Hold still and upright for the first photo.');
      ui('sensor').textContent=permissions.some(s=>s.value==='denied')?'Sensor access restricted. Manual angles are available.':'Waiting for device orientation…';
      let recent=null,frameCallback=null;
      function sample(pose){
        if(capturing!==run)return;
        const hit=run.sweep.observe(pose.heading);
        if(hit.complete){void closeSweep(run);return;}
        const mediaTime=run.presentedTime ?? lens.currentTime;
        if(hit.sector!==null && !run.pending && mediaTime!==run.lastMediaTime)void captureFrame(run,hit.sector,pose,hit.bearing);
        if(!run.pending)updateProgress(run,hit.bearing);
      }
      const unwatch=watchPose(frontFacing(),pose=>{
        recent={pose,at:performance.now()};sample(pose);
      },s=>ui('sensor').textContent=s);
      function nextFrame(now,meta){
        if(capturing!==run)return;
        run.presentedTime=meta.mediaTime;
        if(recent && now-recent.at<350)sample(recent.pose);
        if(capturing===run)frameCallback=lens.requestVideoFrameCallback(nextFrame);
      }
      if(lens.requestVideoFrameCallback)frameCallback=lens.requestVideoFrameCallback(nextFrame);
      stopSensors=()=>{unwatch();if(frameCallback!==null)lens.cancelVideoFrameCallback(frameCallback);};
    }catch(e){if(capturing===run)cancel(e.message);}
  }
  async function analyzeMissing(){
    if(!saved)return;
    analyzing=true;controls();ui('sensor').textContent='';
    const scan=saved,queue=scan.frames.filter(f=>!f.result);
    let done=12-queue.length;
    const progress=()=>status('Inkling 2 Mini · '+done+' / 12 views analyzed…');
    progress();renderSurvey(scan);controls();
    async function worker(){
      while(queue.length){
        const frame=queue.shift(),controller=new AbortController(),timer=setTimeout(()=>controller.abort(),75000);
        try{
          const response=await fetch('/camera-captions/analyze?model=inkling&max_words='+scan.words+'&language='+(scan.language??'de')+'&spatial='+(scan.spatialDomain??'indoor')+'&fov='+scan.fov,
            {method:'POST',headers:{'Content-Type':'image/jpeg'},body:frame.photo,signal:controller.signal});
          if(!response.headers.get('content-type')?.includes('application/json'))throw Error('Server returned HTTP '+response.status+'. Retry this view.');
          const data=await response.json();
          if(!response.ok)throw Error(data.error || 'Provider returned HTTP '+response.status);
          if(!data.scene || !Array.isArray(data.objects))throw Error('No usable caption received.');
          frame.result={scene:data.scene,objects:data.objects,spatial:data.spatial,model:data.model,provider:data.provider,elapsed_ms:data.elapsed_ms};delete frame.error;done++;
        }catch(e){frame.error=e.name==='AbortError'?'The request timed out.':e.message;}
        finally{clearTimeout(timer);if(stored){try{await saveFrame(scan.created,frame);}catch{stored=false;}}progress();}
      }
    }
    await Promise.all([worker(),worker()]);renderSurvey(scan);analyzing=false;controls();
    status(done+' / 12 views analyzed. '+(done<12?'Unfinished views and their photos are available to retry. ':'')+
      (stored?'Scan saved on this device.':'Browser storage unavailable. Download your map before leaving.'));
  }
  ui('start').onclick=()=>void start('sensors');ui('manual').onclick=()=>void start('manual');
  ui('next').onclick=()=>{const run=capturing;if(run?.mode!=='manual'||!run.ready||run.pending)return;
    const i=run.frames.size;if(i===12)void closeSweep(run);
    else void captureFrame(run,i,{pitch:0,roll:0,source:'Manual angles',compassHeading:null},i*30);};
  ui('cancel').onclick=()=>cancel();ui('retry').onclick=()=>{if(!analyzing && !capturing)void analyzeMissing();};
  ui('forget').onclick=async()=>{
    if(analyzing || capturing)return;
    try{await forgetSurvey();saved=null;renderSurvey(null);names.forEach(n=>n.className='');status('Saved room scan deleted.');}
    catch{status('Browser storage could not be cleared.');}
  };
  document.getElementById('circle-scan').addEventListener('toggle',e=>{if(!e.target.open)cancel();});
  window.addEventListener('pagehide',()=>cancel());
  document.addEventListener('visibilitychange',()=>{if(document.hidden)cancel('Scan stopped when the page went into the background. No scan photos were sent.');});
  video.addEventListener('emptied',()=>{if(capturing?.ready && video.srcObject!==capturing.stream)cancel('Camera changed. Start a new scan.');});
  try{saved=await loadSurvey();if(saved){renderSurvey(saved);status('Latest room scan restored from this device.');}}
  catch{status('Browser storage unavailable. You can still scan and download a map.');}
  finally{loading=false;controls();}
}
