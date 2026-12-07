// Voice Lab expects two aligned channels in each 32 ms packet, mic then playback.
export class VoiceLabCapture {
  constructor() {this.reset();}
  reset() {this.packet = new Int16Array(1024); this.used = 0;}
  feed(ws, mic, reference) {
    for(let i=0;i<mic.length;i++) {
      this.packet[this.used]=Math.round(32767*Math.max(-1,Math.min(1,mic[i])));
      this.packet[512+this.used]=Math.round(32767*Math.max(-1,Math.min(1,reference[i])));
      if(++this.used===512){
        ws.send(this.packet);
        this.used=0;
      }
    }
  }
}
