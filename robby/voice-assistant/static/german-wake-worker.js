/* One in-flight hop per microphone. Use the same listener and operating points as the release. */
importScripts('/static/vendor/onnxruntime/ort.min.js?v=1.20.1');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = '/static/vendor/onnxruntime/';

let detector, previousEnd = 0, generation = 0;
self.onmessage = async ({data}) => {
  try {
    if (data.type === 'init') {
      const base = data.version === 'v3' ? '/desk-robot/wakewords-de/v3/' : '/desk-robot/wakewords-de/v2/';
      const {GermanWakewords} = await import(base + (data.version === 'v3' ? 'wakewords.js?v=six-2' : 'wakewords.js'));
      detector = await GermanWakewords.load(ort, base);
      self.postMessage({type:'ready'});
    } else if (data.type === 'reset') {
      generation++;
      previousEnd = 0;
      detector?.reset();
    } else if (data.type === 'hop' && detector) {
      const epoch = generation, start = performance.now(), pcm = new Float32Array(data.samples);
      if (previousEnd !== data.end - pcm.length) detector.reset();
      previousEnd = data.end;
      const result = await detector.step(pcm);
      if (generation === epoch) self.postMessage({type:'scores', end:data.end, scores:result.scores,
        events:result.events, ms:performance.now()-start});
    }
  } catch (error) {
    self.postMessage({type:'error', message:String(error.message || error)});
  }
};
