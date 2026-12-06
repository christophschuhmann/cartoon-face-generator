// Device-local speaker hints. The caller owns consent, profile storage and playback exclusion.
export const speakerModel = 'wespeaker-resnet34-lm-q8-cmn-split-v1';
const dimensions = 256;

function validVector(v) {
  return v?.length === dimensions && Array.from(v).every(Number.isFinite);
}
function cosine(a, b) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < dimensions; i++) {
    ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i];
  }
  return aa && bb ? ab / Math.sqrt(aa * bb) : -1;
}

export function matchSpeaker(vector, profiles) {
  const unknown = {status:'unknown', name:null, score:null, margin:null};
  if (!validVector(vector)) return unknown;
  const byName = new Map();
  for (const p of profiles) {
    if (!p?.name || (p.model && p.model !== speakerModel) || !validVector(p.embedding)) continue;
    const score = cosine(vector, p.embedding);
    byName.set(p.name, Math.max(byName.get(p.name) ?? -1, score));
  }
  const ranked = [...byName.entries()].sort((a,b) => b[1] - a[1]);
  if (!ranked.length) return unknown;
  const [name, score] = ranked[0];
  const margin = ranked.length > 1 ? score - ranked[1][1] : null;
  const status = score < .40 ? 'unknown' :
    (score >= .63 && (margin === null || margin >= .12)) ||
    (score >= .58 && margin !== null && margin >= .22) ? 'known' : 'uncertain';
  return {status, name:status === 'known' ? name : null, score, margin};
}

// Dedicated worker subrequests can bypass Android WebViewClient's APK asset handler.
// Reading the packaged files through the document keeps the worker fully offline on Android.
async function createWorker(signal, urls) {
  const relative = path => new URL('./'+path,import.meta.url);
  if (!globalThis.RobbyVault) return new Worker(relative('speaker-worker.js'));
  const files = {
    runtime:'vendor/onnxruntime/ort.min.js', features:'speaker-fbank.js', worker:'speaker-worker.js',
    mjs:'vendor/onnxruntime/ort-wasm-simd-threaded.mjs', wasm:'vendor/onnxruntime/ort-wasm-simd-threaded.wasm',
    'silero_vad.onnx':'speaker-models/silero_vad.onnx', 'wespeaker_uint8.onnx':'speaker-models/wespeaker_uint8.onnx'
  };
  const assets=Object.fromEntries(await Promise.all(Object.entries(files).map(async ([name,path]) => {
    const r=await fetch(relative(path),{signal});
    if(!r.ok) throw Error('Speaker model assets are unavailable.');
    return [name, await r.arrayBuffer()];
  })));
  if(signal.aborted) throw Error('Local speaker processing stopped.');
  const urlForJS = parts => {
    const url=URL.createObjectURL(new Blob(parts,{type:'application/javascript'}));
    urls.push(url);
    return url;
  };
  const factoryUrl=urlForJS([assets.mjs]);
  // Emscripten resolves its WASM filename before examining the in-memory bytes.
  // A relative URL has no base in a blob module, so supply its documented locateFile hook.
  const moduleUrl=urlForJS(['import create from ',JSON.stringify(factoryUrl),
    '; export default config => create({...config,locateFile:name=>name});']);
  const workerUrl=urlForJS([assets.runtime,';\n',assets.features,';\nself.speakerModuleUrl=',JSON.stringify(moduleUrl),';\n',assets.worker]);
  const worker=new Worker(workerUrl);
  const bytes={wasm:assets.wasm,'silero_vad.onnx':assets['silero_vad.onnx'],'wespeaker_uint8.onnx':assets['wespeaker_uint8.onnx']};
  worker.postMessage({bytes},Object.values(bytes));
  return worker;
}

export class LocalSpeaker {
  constructor() {
    this.worker = null;
    this.pending = null;
    this.urls = [];
    this.controller = null;
  }
  async embed(pcm) {
    if (!(pcm instanceof Float32Array) || pcm.length < 38400) throw Error('Need at least 2.4 seconds of microphone speech.');
    if (this.pending) throw Error('A speaker estimate is already running.');
    const audio = pcm.slice(-16000 * 6);
    return new Promise((resolve,reject) => {
      const timer = setTimeout(() => this.close('Local speaker processing timed out.'),45000);
      this.pending = {resolve,reject,timer};
      const submit = () => this.worker.postMessage(audio,[audio.buffer]);
      if(this.worker) { submit(); return; }
      const controller=this.controller=new AbortController();
      createWorker(controller.signal,this.urls).then(worker => {
        if(controller.signal.aborted) {worker.terminate();return;}
        this.worker=worker;
        worker.onmessage = ({data}) => {
          if (!this.pending) return;
          const {resolve,reject,timer}=this.pending;
          clearTimeout(timer);
          this.pending=null;
          if(data.error) reject(Error(data.error));
          else resolve({...data,model:speakerModel});
        };
        worker.onerror = e => this.close(e.message || 'Local speaker processing failed.');
        submit();
      }).catch(e => {if(!controller.signal.aborted) this.close(e.message);});
    });
  }
  close(message = 'Local speaker processing stopped.') {
    this.controller?.abort();
    this.controller=null;
    this.worker?.terminate();
    this.worker=null;
    for(const url of this.urls) URL.revokeObjectURL(url);
    this.urls=[];
    if(this.pending) {
      clearTimeout(this.pending.timer);
      this.pending.reject(Error(message));
      this.pending=null;
    }
  }
}
