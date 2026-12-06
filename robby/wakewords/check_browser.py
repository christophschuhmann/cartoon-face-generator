"""Replay the released evaluation WAV through real single-thread Chromium/WASM."""
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,contextlib,json,mimetypes,shutil,subprocess,tempfile,threading
from pathlib import Path
import soundfile as sf
from frontend import ROOT

PAGE="""<!doctype html><meta charset="utf-8"><title>Wakeword runtime test</title>
<script src="/ort/ort.min.js"></script><script>
async function test(){
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='/ort/';
const {GermanWakewords}=await import('/wakewords.js');
const detector=await GermanWakewords.load(ort,'/models/','default');
const pcm=new Float32Array(await (await fetch('/audio')).arrayBuffer()),events=[],times=[];
for(let at=0;at+2560<=pcm.length;at+=2560){
 let ts=performance.now();const r=await detector.step(pcm.subarray(at,at+2560));
 for(const word of r.events)events.push({seconds:r.seconds,word});
 times.push(performance.now()-ts);
}
times.shift();times.sort((a,b)=>a-b);
return {events,hops:times.length+1,p50_ms:times[Math.floor(times.length*.5)],p95_ms:times[Math.floor(times.length*.95)],userAgent:navigator.userAgent};
}
onload=async()=>{let result;try{result=await test();}catch(e){result={error:String(e),stack:e.stack};}
await fetch('/done',{method:'POST',body:JSON.stringify(result)});};
</script>"""
def main():
    a=argparse.ArgumentParser();a.add_argument('--vendor',type=Path,default=Path(os.environ.get('WAKE_ORT_WEB',str(ROOT/'assets/ort-web'))))
    a.add_argument('--tiny',action='store_true');a.add_argument('--reference',action='store_true');a.add_argument('--chrome',default=shutil.which('google-chrome'));args=a.parse_args()
    pcm,sr=sf.read(ROOT/'examples'/('reference-voices.wav' if args.reference else 'commands-and-confusables.wav'),dtype='float32');assert sr==16000
    result={};done=threading.Event()
    profile='tiny' if args.tiny else 'default'
    html=PAGE.replace("load(ort,'/models/','default')","load(ort,'/models/','"+profile+"')")
    assets={'/':(html.encode(),'text/html'),'/audio':(pcm.tobytes(),'application/octet-stream'),'/wakewords.js':((ROOT/'wakewords.js').read_bytes(),'text/javascript')}
    for root,folder in [('/ort/',args.vendor),('/models/',ROOT/'models')]:
        for p in folder.iterdir():
            if p.suffix in ('.js','.mjs','.wasm','.onnx','.json'):
                assets[root+p.name]=(p.read_bytes(),mimetypes.guess_type(str(p))[0] or 'application/octet-stream')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in assets:return self.send_error(404)
            data,mime=assets[self.path];self.send_response(200);self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if self.path!='/done':return self.send_error(404)
            result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(204);self.end_headers();done.set()
        def log_message(self,*a):pass
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as host,tempfile.TemporaryDirectory() as work:
        threading.Thread(target=host.serve_forever,daemon=True).start()
        child=subprocess.Popen([args.chrome,'--headless','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--disable-background-networking','--user-data-dir='+work,
            'http://127.0.0.1:'+str(host.server_port)+'/'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            if not done.wait(90):raise TimeoutError('Browser did not return results')
        finally:
            child.terminate()
            try:child.wait(timeout=8)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            host.shutdown()
    if 'error' in result:raise RuntimeError(result['error'])
    expected=json.loads((ROOT/'reports'/('reference-native.json' if args.reference else ('runtime-tiny.json' if args.tiny else 'runtime.json'))).read_text())['events']
    actual=result['events']
    assert [r['word'] for r in expected]==[r['word'] for r in actual],(expected,actual)
    deltas=[round(1000*abs(a['seconds']-b['seconds'])) for a,b in zip(expected,actual)]
    result['max_cpu_wasm_delta_ms']=max(deltas,default=0)
    assert max(deltas,default=0)<=160,(expected,actual)
    (ROOT/'reports'/('reference-browser.json' if args.reference else ('browser-tiny.json' if args.tiny else 'browser.json'))).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
