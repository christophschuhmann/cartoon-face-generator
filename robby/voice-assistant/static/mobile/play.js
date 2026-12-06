// The playback clock measures audio that reached the device. It also covers PTT underruns.
const remembered = new Set(['spin','carousel','grimace','somersault','wink','nod','shake','eye_roll','curious']);
const day = 86400000;
export class MobilePlay {
  constructor(storage, persistent) {
    this.storage = storage;
    this.key = 'robby.mobile.visibleActions';
    this.events = [];
    this.persistent = persistent;
    this.lastSpin = -Infinity;
    this.resetTurn();
    try {
      if (persistent) {
        const saved = JSON.parse(storage.getItem(this.key) || '[]');
        if (Array.isArray(saved)) this.events = saved.filter(e => e && remembered.has(e.kind)
          && ['idle','monologue','conversation'].includes(e.reason) && Number.isSafeInteger(e.at)).slice(-6);
      } else storage?.removeItem(this.key);
    } catch { /* The current conversation also works with volatile storage. */ }
  }
  resetTurn() { this.spunReply = null; this.soberReply = null; }
  snapshot(now = Date.now()) {
    this.events = this.events.filter(e => e.at > now-day && e.at <= now+5000);
    return this.events;
  }
  clear(persistent = this.persistent) {
    this.events = [];
    this.persistent = persistent;
    try { this.storage?.removeItem(this.key); } catch {}
  }
  trySpin(actions, position, now) {
    if (!position || position.sample < 18*24000 || position.id === this.spunReply ||
        position.id === this.soberReply || now-this.lastSpin < 90000 || actions.queue.length) return;
    if (actions.play([{kind:'spin',scope:'body',direction:'clockwise',duration_s:3}], 'monologue', now)) {
      this.spunReply = position.id;
      this.lastSpin = now;
    }
  }
  observe(entry, now, reduced, at = Date.now()) {
    // A scheduled follow-on can be cancelled. Record only after actual visible frames.
    if (!entry || entry === this.observed || now-entry.start < 200 || now >= entry.end ||
        !remembered.has(entry.step.kind) ||
        (reduced && ['spin','carousel','somersault','nod','shake'].includes(entry.step.kind))) return false;
    this.observed = entry;
    const reason = {idle:'idle',monologue:'monologue',requested:'conversation'}[entry.source];
    if (!reason) return false;
    this.snapshot(at);
    this.events.push({kind:entry.step.kind, reason, at});
    this.events = this.events.slice(-6);
    if (this.persistent) try { this.storage.setItem(this.key, JSON.stringify(this.events)); } catch {}
    return true;
  }
}
