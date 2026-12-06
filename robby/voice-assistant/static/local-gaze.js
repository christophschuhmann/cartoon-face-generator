// The same eye midpoint and pan/tilt mapping as the classic web room. Load the
// worker's assets through the document so Android's APK asset handler serves them.
import {GazeTracker} from './gaze.js';

async function asset(path, signal) {
  const r=await fetch(new URL('./deps/'+path,import.meta.url),{signal});
  if(!r.ok)throw Error('Blickmodell konnte nicht geladen werden.');
  return r.arrayBuffer();
}
const workerCode=`
let detector;
self.onmessage=async({data})=>{
  try{
    if(data.model){
      detector=await self.exports.FaceLandmarker.createFromOptions(
        {wasmLoaderPath:data.loader,wasmBinaryPath:data.wasm},
        {baseOptions:{modelAssetBuffer:new Uint8Array(data.model),delegate:'CPU'},
         runningMode:'VIDEO',numFaces:1});
      self.postMessage({ready:true});return;
    }
    const result=detector.detectForVideo(data.frame,data.at);
    const p=result.faceLandmarks[0];
    self.postMessage({at:data.at,eyes:p?[p[33],p[133],p[362],p[263]]:null});
  }catch(e){self.postMessage({error:String(e.message||e)});}
  finally{data.frame?.close();}
};`;
export class LocalGaze {
  constructor(report=()=>{}){
    this.tracker=new GazeTracker();this.report=report;this.urls=[];
  }
  async start(video){
    this.stop();const ctrl=this.ctrl=new AbortController();
    try{
      const [bundle,loader,wasm,model]=await Promise.all([
        'mediapipe-vision-0.10.21.js','wasm/vision_wasm_nosimd_internal.js',
        'wasm/vision_wasm_nosimd_internal.wasm','face_landmarker.task'
      ].map(p=>asset(p,ctrl.signal)));
      if(ctrl.signal.aborted)return;
      const blob=(parts,type)=>{const u=URL.createObjectURL(new Blob(parts,{type}));this.urls.push(u);return u;};
      const script=blob(['self.exports={};\n',bundle,'\n;',workerCode],'application/javascript');
      const w=this.worker=new Worker(script);
      const fail=reason=>{if(this.ctrl===ctrl){console.warn("Local gaze:",String(reason?.message||reason));this.stop();this.report('Blickfolge nicht verfügbar');}};
      w.onerror=fail;
      w.onmessage=({data})=>{
        if(ctrl.signal.aborted)return;
        if(data.error){fail(data.error);return;}
        if(data.ready){this.timer=setInterval(tick,200);return;}
        busy=false;
        if(data.eyes){
          const p=[];[33,133,362,263].forEach((i,j)=>p[i]=data.eyes[j]);
          this.tracker.observe({faceLandmarks:[p]},width,height,data.at);
        }
      };
      let busy=false,width=0,height=0,previous=-1;
      const tick=async()=>{
        if(busy||video.readyState<2||document.hidden||video.currentTime===previous)return;
        busy=true;previous=video.currentTime;width=video.videoWidth;height=video.videoHeight;
        try{
          const at=performance.now(),frame=await createImageBitmap(video);
          if(ctrl.signal.aborted){frame.close();return;}
          w.postMessage({frame,at},[frame]);
        }catch(error){if(!ctrl.signal.aborted)fail(error);}
      };
      w.postMessage({model,loader:blob([loader],'application/javascript'),wasm:blob([wasm],'application/wasm')},[model]);
    }catch(error){if(!ctrl.signal.aborted){console.warn('Local gaze setup:',error.message);this.stop();this.report('Blickfolge nicht verfügbar');}}
  }
  stop(){
    this.ctrl?.abort();this.ctrl=null;clearInterval(this.timer);
    this.worker?.terminate();this.worker=null;
    for(const url of this.urls)URL.revokeObjectURL(url);
    this.urls=[];this.tracker.resetTracking();
  }
}
