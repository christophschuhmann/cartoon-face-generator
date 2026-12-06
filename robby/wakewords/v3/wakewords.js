/** Call step serially with 160 ms of mono 16 kHz PCM. Audio stays on the client. */
export class GermanWakewords {
  static async load(ort, base = './models/', profile = 'default') {
    if (profile !== 'default') throw new RangeError('This bundle contains the six-command default profile');
    const configResponse = await fetch(base + 'config.json', {cache:'no-cache'});
    if (!configResponse.ok) throw new Error('Could not load wakeword settings');
    const detector = new GermanWakewords();
    detector.config = await configResponse.json();
    detector.ort = ort;
    detector.session = await ort.InferenceSession.create(base + detector.config.model + '?sha=' + detector.config.sha256, {executionProviders: ['wasm']});
    detector.reset();
    return detector;
  }
  reset() {
    this.history = new Float32Array(this.config.window_samples);
    this.samples = 0;
    this.recent = this.config.words.map(() => []);
    this.last = this.config.words.map(() => -Infinity);
  }
  async step(pcm) {
    const config = this.config;
    if (pcm.length !== config.hop_samples) throw new RangeError('Expected 2,560 normalized mono samples at 16 kHz');
    this.history.copyWithin(0, pcm.length);
    this.history.set(pcm, this.history.length - pcm.length);
    this.samples += pcm.length;
    const input = new this.ort.Tensor('float32', this.history, [1, this.history.length]);
    const output = await this.session.run({pcm: input});
    const seconds = this.samples / config.sample_rate;
    const scores = {}, events = [];
    for (const [i, word] of config.words.entries()) {
      const rule = config.operating_points[word];
      scores[word] = output.scores.data[i];
      const recent = this.recent[i];
      recent.push(scores[word]);
      if (recent.length > rule.hits) recent.shift();
      const evidence = rule.aggregation === 'mean' ? recent.reduce((a,b) => a+b, 0) / recent.length : Math.min(...recent);
      if (recent.length === rule.hits && evidence >= rule.threshold && seconds - this.last[i] >= config.cooldown_seconds) {
        this.last[i] = seconds;
        events.push(word);
      }
    }
    return {seconds, scores, events};
  }
}
