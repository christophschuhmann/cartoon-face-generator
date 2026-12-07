"""Run a speech round trip in both modes of an installed APK on a test emulator.

Start Robby, grant microphone permission and forward its test WebView's DevTools
socket with adb. Pass that local port and a WAV saying "Wie viel ist zwei plus
zwei?". The emulator opens its microphone normally. Web Audio mixes this known
utterance into the microphone source feeding the production capture worklet.
"""

import argparse
import asyncio
import base64
import json
import re
import subprocess

from aiohttp import ClientSession

PROBE = """
(() => {
  const state = window.labTest = {events:[], sent:0, played:0, micPeak:0, controls:[], peak:0, rate:0, acks:0};
  const source = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function(stream) {
    const mic = source.call(this,stream), input = this.createGain();
    mic.connect(input); state.input=input; state.stream=stream;
    return input;
  };
  const play = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function(...args) {
    if(this.buffer && this.buffer!==state.question){
      state.played++; state.rate=this.buffer.sampleRate;
      for(const x of this.buffer.getChannelData(0))state.peak=Math.max(state.peak,Math.abs(x));
    }
    return play.apply(this,args);
  };
  const Original = WebSocket;
  window.WebSocket = class extends Original {
    constructor(url,...args){
      super(url,...args); state.path=new URL(url).pathname;
      this.addEventListener('message',e=>{
        if(typeof e.data==='string')state.events.push(JSON.parse(e.data));
      });
    }
    send(data){
      if(typeof data==='string'){
        if(data.includes('memory_init') || data.startsWith('camera-frame:'))throw Error('Unexpected personal context on Voice Lab socket');
        if(data.startsWith('buddy:browser:'))state.controls.push(data);
        if(data.startsWith('played:'))state.acks++;
      }else {
        state.sent++;
        const pcm=data instanceof ArrayBuffer?new Int16Array(data,8):data;
        for(const n of pcm)state.micPeak=Math.max(state.micPeak,Math.abs(n));
      }
      return super.send(data);
    }
  };
  window.speakFixture = async b64=>{
    const ctx=state.input.context;
    const pcm=new Int16Array(Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer);
    const buffer=ctx.createBuffer(1,pcm.length,16000);
    state.question=buffer; const channel=buffer.getChannelData(0);
    pcm.forEach((v,i)=>channel[i]=v/32768);
    const player=ctx.createBufferSource(); player.buffer=buffer; player.connect(state.input);
    await new Promise(resolve=>{player.onended=resolve;player.start()}); player.disconnect();
  };
})()
"""


class Page:
    def __init__(self, socket):
        self.socket = socket
        self.seq = 0

    async def command(self, method, **params):
        self.seq += 1
        await self.socket.send_json(dict(id=self.seq, method=method, params=params))
        while True:
            msg = await self.socket.receive_json(timeout=30)
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    async def js(self, expression):
        r = await self.command(
            "Runtime.evaluate",
            expression=expression,
            awaitPromise=True,
            returnByValue=True,
            userGesture=True,
        )
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"])
        return r["result"].get("value")

    async def wait(self, expression, seconds=45):
        try:
            async with asyncio.timeout(seconds):
                while not await self.js(expression):
                    await asyncio.sleep(0.2)
        except TimeoutError:
            print(
                await self.js(
                    "({status:statusText.textContent,events:labTest.events.slice(-4),sent:labTest.sent,played:labTest.played,micPeak:labTest.micPeak,controls:labTest.controls})"
                )
            )
            raise


async def run(page, mode, audio):
    await page.js("document.querySelector('#settings').click()")
    await page.js(f"""document.querySelector('input[name=mode][value={mode}]').click();
    var select=document.querySelector('#route');select.value='roboteur';select.dispatchEvent(new Event('change'));
    document.querySelector('#labVoice').value={'"small_rl"' if mode == "live" else '""'};
    document.querySelector('#save').click();""")
    await page.wait("!document.querySelector('#sheet').open")
    # Use genuine touch events so pointer capture, release and Android autoplay run normally.
    x, y = await page.js(
        "(()=>{const r=document.querySelector('#speak').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})()"
    )

    async def touch(kind):
        await page.command(
            "Input.dispatchTouchEvent",
            type=kind,
            touchPoints=[dict(x=x, y=y)] if kind == "touchStart" else [],
        )

    await touch("touchStart")
    if mode == "live":
        await touch("touchEnd")
    await page.wait("labTest.input && labTest.events.some(m=>m.type==='live_ready')")
    if mode == "live":
        await page.wait(
            "labTest.events.some(m=>m.type==='roboteur_voice' && m.voice==='small_rl')"
        )
    await page.js("speakFixture(" + json.dumps(audio) + ")")
    if mode == "hold":
        assert await page.js("labTest.sent===0")
        await touch("touchEnd")
        await page.wait(
            "labTest.stream.getAudioTracks().every(t=>t.readyState==='ended')"
        )
    await page.wait(
        "labTest.acks>0 && labTest.events.some(m=>m.type==='turn_done')", 120
    )
    result = await page.js("""({path:labTest.path,heard:labTest.events.find(m=>m.type==='user_turn')?.text,
      answer:labTest.events.filter(m=>m.type==='transcript').map(m=>m.text).join(''),rate:labTest.rate,
      played:labTest.played,peak:labTest.peak,errors:labTest.events.filter(m=>m.type==='error')})""")
    print(mode, json.dumps(result, ensure_ascii=False), flush=True)
    assert result["path"] == "/desk-robot/roboteur/ws" and result["rate"] == 48000
    assert (
        result["heard"]
        and re.search(r"vier|\b4\b", result["answer"], re.I)
        and result["peak"] > 0.005
        and not result["errors"]
    )
    if mode == "hold":
        assert await page.js(
            "JSON.stringify(labTest.controls)===JSON.stringify(['buddy:browser:begin','buddy:browser:go'])"
        )
    if mode == "live":
        await touch("touchStart")
        await touch("touchEnd")
        await page.wait(
            "labTest.stream.getAudioTracks().every(t=>t.readyState==='ended')"
        )
    await page.js("window.robbySuspend()")


async def main(port, wav):
    audio = base64.b64encode(
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                wav,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        )
    ).decode()
    async with ClientSession() as http:
        async with http.get(f"http://127.0.0.1:{port}/json/list") as response:
            targets = await response.json(content_type=None)
        url = next(
            t["webSocketDebuggerUrl"]
            for t in targets
            if t["url"].endswith("/desk-robot/mobile/")
        )
        async with http.ws_connect(url) as ws:
            page = Page(ws)
            for mode in ("hold", "live"):
                await page.command("Page.reload")
                await asyncio.sleep(1)
                await page.wait("!!document.querySelector('#speak:enabled')")
                await page.js(PROBE)
                await run(page, mode, audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("wav")
    args = parser.parse_args()
    asyncio.run(main(args.port, args.wav))
