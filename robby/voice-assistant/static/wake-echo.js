// The Buddy recognizer runs before upload. Use a second worklet input for
// Robby's playout so the browser can remove speaker leakage locally.
const maxDelay = 4096; // 256 ms at the capture rate of 16 kHz
const blockSize = 320;

export class WakeEcho {
  constructor() {
    this.history = new Float32Array(maxDelay + blockSize);
    this.lag = null;
    this.gain = 0;
    this.adjacent = 0;
    this.fractionGain = 0;
    this.quiet = 0;
  }

  clean(mic, output) {
    const n = mic.length, history = this.history, end = history.length - n;
    history.copyWithin(0, n);
    history.set(output, end);
    let power = 0, outputPower = 0;
    for (let i = 0; i < n; i++) {
      power += mic[i] * mic[i];
      outputPower += output[i] * output[i];
    }
    this.quiet = outputPower > 1e-8 ? 0 : this.quiet + n;
    if (this.quiet > maxDelay) {
      this.lag = null;
      return mic;
    }
    if (power < 1e-8) return mic;

    let best = 0, lag = 0, gain = 0;
    const measure = (delay, step) => {
      let dot = 0, refPower = 0, nearPower = 0;
      for (let i = 0; i < n; i += step) {
        const far = history[end - delay + i], near = mic[i];
        dot += far * near;
        refPower += far * far;
        nearPower += near * near;
      }
      const score = dot * dot / (nearPower * refPower + 1e-14);
      if (refPower > 1e-7 && score > best) {
        best = score;
        lag = delay;
        gain = dot / refPower;
      }
    };
    if (this.lag !== null) measure(this.lag, 1);
    if (best < .8) {
      for (let d = 0; d <= maxDelay; d += 4) measure(d, 8);
      const coarse = lag;
      best = 0;
      for (let d = Math.max(0, coarse - 4); d <= Math.min(maxDelay, coarse + 4); d++) measure(d, 1);
    }
    if (best > .85 && Math.abs(gain) < 2) {
      this.lag = lag;
      this.gain = gain;
      this.adjacent = lag;
      this.fractionGain = 0;
      // The playout and capture clocks rarely align to a whole sample.
      // Fit a second tap on the adjacent sample for fractional delays.
      let bestResidual = power * (1 - best);
      for (const adjacent of [lag - 1, lag + 1]) {
        if (adjacent < 0 || adjacent > maxDelay) continue;
        let aa = 0, ab = 0, bb = 0, ay = 0, by = 0;
        for (let i = 0; i < n; i++) {
          const a = history[end - lag + i], b = history[end - adjacent + i];
          aa += a * a;
          ab += a * b;
          bb += b * b;
          ay += a * mic[i];
          by += b * mic[i];
        }
        const determinant = aa * bb - ab * ab;
        if (determinant <= 1e-8 * aa * bb) continue;
        const g = (bb * ay - ab * by) / determinant, h = (aa * by - ab * ay) / determinant;
        const residual = power - g * ay - h * by;
        if (residual < bestResidual && Math.abs(g) + Math.abs(h) <= 1.6 * Math.abs(gain)) {
          bestResidual = residual;
          this.gain = g;
          this.adjacent = adjacent;
          this.fractionGain = h;
        }
      }
    }
    if (this.lag === null) return mic;

    // Keep the last echo-only gain during double talk. Fitting the gain on
    // the mixture could subtract syllables of the person issuing the command.
    const out = new Float32Array(n);
    let residual = 0;
    for (let i = 0; i < n; i++) {
      out[i] = mic[i] - this.gain * history[end - this.lag + i] - this.fractionGain * history[end - this.adjacent + i];
      residual += out[i] * out[i];
    }
    if (residual < Math.min(n * 1e-6, power * .002)) out.fill(0);
    return residual <= power * 1.03 ? out : mic;
  }
}
