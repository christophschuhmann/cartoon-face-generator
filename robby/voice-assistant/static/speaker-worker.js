let packaged;
if (!self.speakerModuleUrl) importScripts('./vendor/onnxruntime/ort.min.js','./speaker-fbank.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = self.speakerModuleUrl ? {mjs:self.speakerModuleUrl} : new URL('./vendor/onnxruntime/', self.location).href;
ort.env.logLevel = 'error';
let sessions;

function models() {
  const load = name => ort.InferenceSession.create(packaged ? new Uint8Array(packaged[name]) : new URL('./speaker-models/'+name,self.location).href,
    {executionProviders:['wasm'], graphOptimizationLevel:'all'});
  // Await the first initialization before the second session enters the WASM runtime.
  if (!sessions) sessions = (async () => [await load('silero_vad.onnx'), await load('wespeaker_uint8.onnx')])()
    .catch(e => { sessions = null; throw e; });
  return sessions;
}

async function extractSpeech(vad, pcm) {
  const blocks = Math.floor(pcm.length/512);
  let state = new ort.Tensor('float32',new Float32Array(256),[2,1,128]), active = false;
  const rate = new ort.Tensor('int64',BigInt64Array.of(16000n),[]);
  const selected = new Uint8Array(blocks);
  let positive=0;
  for(let i=0;i<blocks;i++) {
    const buf = new Float32Array(576), start=i*512;
    if (i) buf.set(pcm.subarray(start-64,start));
    buf.set(pcm.subarray(start,start+512),64);
    const result = await vad.run({input:new ort.Tensor('float32',buf,[1,576]),state,sr:rate});
    state = result.stateN;
    const p = result.output.data[0];
    active = p >= (active ? .35 : .55);
    if(active) {selected[i]=1;positive++;}
  }
  const speechSeconds=positive*.032;
  if (speechSeconds<2.4) throw Error('Need 2.4 seconds of clear speech. Please say two sentences.');
  let clipped=0;
  const voice = new Float32Array(positive*512);
  for(let i=0,offset=0;i<blocks;i++) if(selected[i]) {
    const chunk=pcm.subarray(i*512,(i+1)*512);
    for(const s of chunk) if(Math.abs(s)>.995) clipped++;
    voice.set(chunk,offset); offset+=512;
  }
  if(clipped/voice.length>.04) throw Error('Microphone audio is clipping. Please speak again.');
  return {voice,speechSeconds};
}
function normalized(x) {
  let energy=0;
  for(const s of x) energy+=s*s;
  if(!Number.isFinite(energy) || energy<=1e-10) throw Error('Speaker estimate is unavailable.');
  return Array.from(x,s=>s/Math.sqrt(energy));
}
async function embedding(model, pcm) {
  const feats=speakerFbank(pcm);
  const result=await model.run({input_features:new ort.Tensor('float32',feats,[1,feats.length/80,80])});
  return normalized(result.last_hidden_state.data);
}

self.onmessage = async ({data:pcm}) => {
  try {
    if(pcm?.bytes && self.speakerModuleUrl) {
      packaged=pcm.bytes;
      ort.env.wasm.wasmBinary=new Uint8Array(packaged.wasm);
      return;
    }
    if (!(pcm instanceof Float32Array) || !pcm.every(Number.isFinite)) throw Error('Invalid microphone samples.');
    if (!pcm.some(s=>Math.abs(s)>.001)) throw Error('No speech detected.');
    const [vad,model]=await models(), start=performance.now();
    const {voice,speechSeconds}=await extractSpeech(vad,pcm);
    const mid=Math.floor(voice.length/2);
    const a=await embedding(model,voice.subarray(0,mid));
    const b=await embedding(model,voice.subarray(mid));
    const consistency=a.reduce((sum,v,i)=>sum+v*b[i],0);
    if (consistency<.28) throw Error('Voice changed or is unclear. Please speak one at a time.');
    const vector=normalized(a.map((x,i)=>x+b[i]));
    self.postMessage({vector,speechSeconds,consistency,inferenceMs:Math.round(performance.now()-start)});
  } catch(e) { self.postMessage({error:e.message || 'Device-local speaker model failed.'}); }
};
