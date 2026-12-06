/* Shared, client-side ONNX inference. Call step serially with 160 ms of 16 kHz mono PCM. */
export class GermanWakewords {
  static async load(ort, base = './models/', profile = 'default') {
    const runner = new GermanWakewords();
    runner.ort = ort;
    const response = await fetch(base + 'config.json');
    if (!response.ok) throw new Error('Cannot read wakeword configuration');
    runner.config = await response.json();
    runner.heads = runner.config.profiles[profile];
    if (!runner.heads) throw new Error('Unknown wakeword profile');
    const load = file => ort.InferenceSession.create(base + file, {executionProviders: ['wasm']});
    const names = Object.keys(runner.heads);
    [runner.mel, runner.encoder, ...runner.classifiers] = await Promise.all([
      load('melspectrogram.onnx'), load('embedding_model.onnx'), ...names.map(k => load(runner.heads[k].file))
    ]);
    runner.names = names;
    if (names.some(k => runner.heads[k].acoustic_weight > 0)) runner.aux = await load(runner.config.acoustic_file);
    runner.reset();
    return runner;
  }

  reset() {
    this.history = new Float32Array(32000);
    this.samples = 0;
    this.cache = {};
    this.counts = Object.fromEntries(this.names.map(k => [k, 0]));
    this.last = Object.fromEntries(this.names.map(k => [k, -Infinity]));
  }

  async run(model, data, shape) {
    const result = await model.run({[model.inputNames[0]]: new this.ort.Tensor('float32', data, shape)});
    return result[model.outputNames[0]].data;
  }

  async step(pcm) {
    if (pcm.length !== 2560) throw new Error('Expected 2,560 normalized mono samples at 16 kHz');
    this.history.copyWithin(0, pcm.length);
    this.history.set(pcm, this.history.length - pcm.length);
    this.samples += pcm.length;
    const time = this.samples / 16000, seen = {}, tiny = {}, scores = {}, events = [];
    for (const [i, name] of this.names.entries()) {
      const k = this.heads[name].pcm_scale;
      if (!seen[k]) {
        const raw = await this.run(this.mel, k === 1 ? this.history : this.history.map(x => x*k), [1,32000]);
        const start = this.cache[k] ? 14 : 0, count = 16-start, width = 76*32;
        const input = new Float32Array(count*width);
        for (let j=start; j<16; j++) for (let n=0; n<width; n++) input[(j-start)*width+n]=raw[j*8*32+n]/10+2;
        const fresh = await this.run(this.encoder, input, [count,76,32,1]);
        const vector = new Float32Array(16*96);
        if (start) vector.set(this.cache[k].subarray(192));
        vector.set(fresh, start*96);
        this.cache[k]=seen[k]=vector;
      }
      tiny[name] = (await this.run(this.classifiers[i],seen[k],[1,16,96]))[0];
    }
    const needed = this.names.some(k => {
      const w = this.heads[k].acoustic_weight || 0;
      return w > 0 && (1-w)*tiny[k]+w >= this.heads[k].threshold;
    });
    const extra = needed ? await this.run(this.aux,this.history,[1,32000]) : null;
    for (const name of this.names) {
      const cfg=this.heads[name], w=cfg.acoustic_weight || 0;
      const index=this.config.acoustic_order.indexOf(name);
      const score=w ? (extra ? (1-w)*tiny[name]+w*extra[index] : null) : tiny[name];
      scores[name]=score;
      this.counts[name]=score!==null && score>=cfg.threshold ? this.counts[name]+1 : 0;
      if (this.counts[name]>=cfg.hits && time-this.last[name]>=this.config.cooldown_seconds) {
        this.last[name]=time; events.push(name);
      }
    }
    return {seconds:time, scores, tiny_scores:tiny, acoustic_evaluated:needed, events};
  }
}
