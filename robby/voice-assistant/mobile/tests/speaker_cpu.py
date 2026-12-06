"""Measure Robby's actual worker in a desktop Chrome or Android WebView DevTools tab.

Run with a dedicated test tab on Robby's origin and public LibriSpeech test-clean fixtures (OpenSLR SLR12).
Requires websocket-client and an ffmpeg executable. No microphone or user profiles used.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
import websocket

def pcm(path):
    data = subprocess.check_output(['ffmpeg','-loglevel','error','-i',str(path),'-t','5','-ac','1','-ar','16000','-f','f32le','-'])
    return base64.b64encode(data).decode()

def run(port, origin, folder):
    with urlopen(f'http://127.0.0.1:{port}/json/list',timeout=10) as res:
        page = next(p for p in json.load(res) if p['type']=='page' and p['url'].startswith(origin+'/'))
    ws = websocket.create_connection(page['webSocketDebuggerUrl'],timeout=90, suppress_origin=True)
    ids = {'a1':'6930-75918-0005', 'a2':'6930-75918-0006',
           'b1':'5639-40744-0002', 'b2':'5639-40744-0032', 'c1':'1320-122617-0012'}
    fixtures = {name:pcm(next(folder.rglob(utt+'.flac'))) for name,utt in ids.items()}
    script = """(async files => {
      const {LocalSpeaker,matchSpeaker} = await import('/static/local-speaker.js');
      const engine = new LocalSpeaker(), rows=[], refs=[], known={};
      const estimate = async (label,pcm,enroll) => {
        const start=performance.now();
        try {
          const {vector,consistency,speechSeconds,inferenceMs}=await engine.embed(pcm);
          const match=matchSpeaker(vector,refs);
          if(enroll) refs.push({name:enroll,embedding:vector});
          known[label]=vector;
          rows.push({label,consistency,speechSeconds,inferenceMs,elapsedMs:Math.round(performance.now()-start),match});
        } catch(e) {rows.push({label,error:e.message});}
      };
      try {
        const inputs=Object.fromEntries(Object.entries(files).map(([name,b64]) =>
          [name,new Float32Array(Uint8Array.from(atob(b64),x=>x.charCodeAt(0)).buffer)]));
        await estimate('enrol A', inputs.a1,'A');
        await estimate('other words A',inputs.a2);
        await estimate('unregistered B',inputs.b1,'B');
        await estimate('other words B',inputs.b2);
        await estimate('unregistered C',inputs.c1);
        const first=inputs.a1, other=inputs.b1;
        const noise=first.map((v,i)=>.85*v+.12*other[i]);
        await estimate('A with quieter B',noise);
        const changed=new Float32Array(first);
        changed.set(other.slice(changed.length/2),changed.length/2);
        await estimate('speaker changed',changed);
        await estimate('silence',new Float32Array(80000));
        if(known['enrol A']) rows.push({label:'indistinguishable profiles',
          match:matchSpeaker(known['enrol A'],['A','B'].map(name=>({name,embedding:known['enrol A']})))});
        return {runtime:navigator.userAgent,rows};
      } finally {engine.close();}
    })("""+json.dumps(fixtures)+')'
    ws.send(json.dumps({'id':0,'method':'Page.reload','params':{'ignoreCache': True}}))
    time.sleep(2)
    ws.send(json.dumps({'id':1,'method':'Runtime.evaluate','params':{'expression':script,'awaitPromise':True,'returnByValue':True}}))
    try:
        while True:
            event=json.loads(ws.recv())
            if event.get('id')==1:
                result=event['result']
                if result.get('exceptionDetails'):raise RuntimeError(result['exceptionDetails'])
                return result['result']['value']
    finally:
        ws.close()

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--origin',default='http://127.0.0.1:8793')
    parser.add_argument('--fixtures',type=Path,required=True)
    args=parser.parse_args()
    result = run(args.port,args.origin,args.fixtures)
    print(json.dumps(result, indent=2))
    rows = {r['label']:r for r in result['rows']}
    for label, status in [('other words A','known'),('unregistered B','unknown'),('other words B','known'),
                          ('unregistered C','unknown'),('A with quieter B','known'),('indistinguishable profiles','uncertain')]:
        assert rows[label].get('match',{}).get('status') == status, (label,rows[label])
    assert 'error' in rows['silence'] and 'error' in rows['speaker changed']
    assert rows['other words B']['match']['name'] == 'B' and rows['other words A']['match']['name'] == 'A'
