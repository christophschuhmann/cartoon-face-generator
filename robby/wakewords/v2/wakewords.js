/** Call step serially with 160 ms of mono 16 kHz PCM. Audio stays on the client. */
export class GermanWakewords {
  static async load(ort, base = './models/', profile = 'default') {
    if (profile !== 'default') throw new RangeError('This bundle contains the v2 default profile');
    const configResponse = await fetch(base + 'config.json');
    if (!configResponse.ok) throw new Error('Could not load wakeword settings');
    const detector = new GermanWakewords();
    detector.config = await configResponse.json();
    detector.ort = ort;
    detector.session = await ort.InferenceSession.create(base + detector.config.model, {executionProviders: ['wasm']});
    detector.reset();
    return detector;
  }
  reset() {
    this.history = new Float32Array(this.config.window_samples);
    this.samples = 0;
    this.counts = this.config.words.map(() => 0);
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
      this.counts[i] = scores[word] >= rule.threshold ? this.counts[i] + 1 : 0;
      if (this.counts[i] >= rule.hits && seconds - this.last[i] >= config.cooldown_seconds) {
        this.last[i] = seconds;
        events.push(word);
      }
    }
    return {seconds, scores, events};
  }
}
