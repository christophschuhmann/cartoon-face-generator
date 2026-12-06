"""Create independent CPU inference bundles and smoke-test each outside the workspace."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
from frontend import ROOT
GUIDE="""# German wake words for Robby

Extract this directory. Python 3.12 and ONNX Runtime 1.22 were used for the CPU tests. All model computations happen locally. A GPU, network connection or API key is unnecessary during inference.

```bash
python -m pip install -r requirements.txt
python detect.py recording.wav
python -m pip install sounddevice
python detect.py --mic
```

The audio-file command prints JSON events. Use `--all-scores` for every decision. The audio-file reader downmixes and resamples. Microphone mode expects a device that supports 16 kHz. A null combined score means the cheap classifier proved that even the highest possible secondary score could not trigger a detection.

For browser use, serve the unzipped files and a local ONNX Runtime Web 1.20.1 distribution over HTTPS or localhost. This example assumes that `ort.min.js` has already loaded, that its WASM files can be found under `./ort/`, and that your audio worklet provides mono PCM resampled to 16,000 Hz.

```js
import { GermanWakewords } from './wakewords.js';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = './ort/';
const detector = await GermanWakewords.load(ort, './models/', 'default');
// For each consecutive block of 2,560 normalized float32 samples:
const result = await detector.step(pcm);
for (const phrase of result.events) console.log(phrase, result.seconds);
```

Feed blocks serially in capture order. Call `detector.reset()` when restarting capture. In an assistant, `hey_robby` can open a turn and `los_bitte` can send it while listening. The calling application chooses the state transitions. Polling, confirmation counts and cooldown are already implemented in both example listeners.

The two learned phrases were tested with held-out synthetic speakers and real background recordings. Recognition varies by speaker and pronunciation. The two profiles and recorded measurements are described in the accompanying research README.
"""
def make():
    modeldir=ROOT/'models';settings=json.loads((modeldir/'config.json').read_text())
    archives={}
    for kind in ['tiny','full']:
        cfg=dict(settings)
        if kind=='tiny':
            tiny=settings['profiles']['tiny'];cfg['profiles']={'tiny':tiny,'default':tiny}
            for k in ('acoustic_file','acoustic_sha256','acoustic_bytes','acoustic_parity_check_max_error'):cfg.pop(k,None)
        files=set(cfg['frontend_sha256'])|{m['file'] for pr in cfg['profiles'].values() for m in pr.values()}
        if 'acoustic_file' in cfg:files.add(cfg['acoustic_file'])
        bundle=ROOT/f'robby-wakewords-de-{kind}.zip'
        with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for n in ('detect.py','frontend.py','wakewords.js'):z.write(ROOT/n,n)
            for n in sorted(files):z.write(modeldir/n,'models/'+n)
            for n in (ROOT/'notices').glob('*'):
                if kind=='tiny' and 'whisper-LICENSE' in n.name:continue
                z.write(n,'notices/'+n.name)
            z.writestr('models/config.json',json.dumps(cfg,indent=2))
            measured=sorted((ROOT/'reports').glob('results-*-final.json'))
            for result in measured:z.write(result,'measurements/'+result.name)
            guide=GUIDE
            if len(measured)==4:
                blind=json.loads((ROOT/'reports/results-blind-final.json').read_text())
                mode='tiny' if kind=='tiny' else 'default'
                guide+='\n## Measurements for this profile\n\n'
                for command,r in blind[mode].items():
                    guide+=f"- {command}: {r['hits']}/{r['n']} detections on eight held-out synthetic voice IDs, with {r['hard_false']}/{r['hard_trials']} triggers on similar phrases.\n"
                guide+='\nAll four test panels are included under measurements/. Each positive synthesis was tested clean and in a background mixture. See results-original-final.json and results-fresh-final.json for false activations on real German speech and environmental recordings.\n'
            z.writestr('README.md',guide)
            z.writestr('requirements.txt','numpy>=1.24\nonnxruntime==1.22.0\nscipy>=1.10\nsoundfile>=0.12\n')
        with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(bundle) as z:
            z.extractall(td)
            run=subprocess.run([sys.executable,'detect.py',str(ROOT/'examples/reference-voices.wav')],cwd=td,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},capture_output=True,check=True)
            events=[json.loads(line) for line in run.stdout.decode().splitlines()]
            assert {w for e in events for w in e['events']}=={'hey_robby','los_bitte'},events
        archives[kind]=dict(file=bundle.name,bytes=bundle.stat().st_size,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),replay_events=sum(len(r['events']) for r in events))
    (ROOT/'reports/bundles.json').write_text(json.dumps(archives,indent=2));print(json.dumps(archives,indent=2))
if __name__=='__main__':make()
