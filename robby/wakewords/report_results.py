"""Generate the README from completed, exact ONNX replay measurements."""
import json
from pathlib import Path
from frontend import ROOT
R=ROOT/'reports'
def load(name):return json.loads((R/name).read_text())
def pct(k,n):return f'{100*k/n:.1f}%' if n else '—'
def count(k,n):return f'{k}/{n} ({pct(k,n)})' if n else '—'
def main():
    suites={k:load(f'results-{k}-final.json') for k in ('original','fresh','pronunciation','blind')}
    names={'original':'Original held-out speakers','fresh':'Three additional checkpoints','pronunciation':'German Hey pronunciation stress test','blind':'Eight reserved Silero voices'}
    cpu=load('runtime.json');browser=load('browser.json');bt=load('browser-tiny.json')
    config=json.loads((ROOT/'models/config.json').read_text());bundles=load('bundles.json')
    text=['# German wake words for Robby','',
    'Two local ONNX classifiers detect **Hey Robby** and **los bitte** from microphone audio. The standalone ZIPs contain both commands, their shared frontend, operating thresholds, a Python CLI and a JavaScript adapter. The live Robby application still uses its existing wakeword settings.','',
    f"- [Tiny download](robby-wakewords-de-tiny.zip) · {bundles['tiny']['bytes']/1024**2:.2f} MiB compressed. The two command heads occupy {config['profiles']['tiny']['hey_robby']['bytes']/1024:.1f} and {config['profiles']['tiny']['los_bitte']['bytes']/1024:.1f} KiB. They share a 2.30 MiB mel and speech-embedding frontend.",
    f"- [Full download](robby-wakewords-de-full.zip) · {bundles['full']['bytes']/1024**2:.2f} MiB compressed. Its default profile can also consult a shared {config['acoustic_bytes']/1024**2:.2f} MiB multilingual acoustic model. The same package accepts `--profile tiny` and `--profile strict`.",
    '- [Training procedure and source revisions](TRAINING.md), [training counts](reports/corpus.json), [model hashes, thresholds and hop counts](models/config.json) and [ZIP hashes](reports/bundles.json).','',
    '## Listen or use a microphone','',
    'After extracting a ZIP, run the following in its directory. The microphone command requires an input device with 16 kHz support.','',
    '```bash','python -m pip install -r requirements.txt','python detect.py recording.wav','python -m pip install sounddevice','python detect.py --mic','```','',
    'A browser can import the included `wakewords.js` module, load ONNX Runtime Web 1.20.1 locally and feed 2,560 normalized mono samples at 16 kHz to `step` every 160 ms. Both listeners return `hey_robby` or `los_bitte`. An assistant should open a turn on the first event and listen for the send command during that turn. Each detector has a two-second cooldown. The complete JS example is in each ZIP.','',
    '## What was measured','',
    'Each original synthetic take was evaluated twice, once clean and once mixed with held-out speech or environmental sounds at 5–15 dB SNR. Both versions use the same underlying utterance. A correct detection must start from 240 ms before to 1 s after the estimated end of the phrase. The negative column counts trials in which a similar-sounding phrase fired the detector at any point. All final numbers below use the released ONNX files, normalized PCM and the streaming application logic running on CPU.','',
    '| Panel | Mode | Hey Robby detected | Hey confusables triggered | Los bitte detected | Los confusables triggered |',
    '|---|---|---:|---:|---:|---:|']
    for panel,r in suites.items():
        for prof in ('tiny','default'):
            h,l=r[prof]['hey_robby'],r[prof]['los_bitte']
            text.append(f"| {names[panel]} | {prof} | {count(h['hits'],h['n'])} | {count(h['hard_false'],h['hard_trials'])} | {count(l['hits'],l['n'])} | {count(l['hard_false'],l['hard_trials'])} |")
    text+=['','The original panel includes two held-out German Piper voices, held-out Humaneness references, VCTK voices, Silero and longer carrier phrases. During development some original and extra-panel failure cases were inspected. The eight-voice blind panel uses new seeded Silero voice identities reserved before final calibration. The pronunciation stress panel specifically elicits /heːj/ and /heː/. Its negative Los examples only provide distractors. Its positive side tests Hey exclusively.','',
           '## Background listening and response time','',
           'Two background sets contain disjoint real recording IDs. The sum covers German FLEURS read speech and ESC-50 environmental audio. A fresh listener starts for each recording. The same recordings were replayed for each profile.','',
           '| Profile | Background duration | Hey false alarms | Los false alarms | Median CPU time per 160 ms | Desktop browser median / p95 |',
           '|---|---:|---:|---:|---:|---:|']
    for prof,label,tm,b in [('tiny','Tiny',load('runtime-tiny.json'),bt),('default','Full',cpu,browser)]:
        bg=[suites[k][prof] for k in ['original','fresh']];h=sum(r['hey_robby']['background_hours'] for r in bg)
        text.append(f"| {label} | {h:.3f} h | {sum(r['hey_robby']['background_alarms'] for r in bg)} | {sum(r['los_bitte']['background_alarms'] for r in bg)} | {tm['cpu_compute_p50_ms']:.1f} ms | {b['p50_ms']:.1f} / {b['p95_ms']:.1f} ms |")
    ex=suites['blind']['default'];text+=['',f"On the reserved voices, the median detection time after the estimated phrase end for a successful full-profile trigger was {ex['hey_robby']['median_delay_ms']:.0f} ms for Hey and {ex['los_bitte']['median_delay_ms']:.0f} ms for Los. The model requires several consecutive above-threshold decisions. Desktop Chrome used single-thread WASM on an AMD Ryzen Threadripper 3960X. The CLI and WASM replay were compared on the same recorded audio. A phone and a physical room microphone were not benchmarked.",'',
        '## Requested negative examples','',
        'These are trials from the eight-voice blind panel. Each entry counts false triggers across clean and mixed renderings.','',
        '| Intended negative | Tiny | Full |','|---|---:|---:|']
    for word in ('hey_robby','los_bitte'):
        for phrase,v in ex[word]['examples'].items():
            tiny=suites['blind']['tiny'][word]['examples'][phrase]
            text.append(f"| {phrase} | {count(tiny['false'],tiny['n'])} | {count(v['false'],v['n'])} |")
    text+=['','## Listening checks and limitations','',
        '- [Mixed commands and close negatives](examples/commands-and-confusables.wav) and [annotations](examples/annotations.json). In this 38-second fixture the two withheld Piper speakers continue talking immediately after the command. See the [actual browser events](reports/browser.json).',
        '- [Reference-voice replay](examples/reference-voices.wav) and [intended phrases](examples/reference-labels.json). The script selects ASR-checked held-out Humaneness and Silero takes with a fixed seed. See the [actual WASM events](reports/reference-browser.json).','',
        'Parakeet independently transcribed all native Piper takes. On the two original test voices, it returned the expected normalized phrase on only 13 of 440 positive Hey takes and 20 of 440 positive Los takes. Common disagreements included “I hope” for an intended Hey and “Hospital” for an intended Los. The main totals retain all labeled attempts. ASR agreement is an imperfect second opinion on short words. The public evaluation data do not contain a physical recording of someone addressing this robot.','',
        'In the full profile, “bloß bitte” remains particularly liable to trigger the send command. Restricting that command to an already open turn bounds the effect of background mistakes. The results describe synthetic voices and the supplied test conditions. Individual voices, microphone acoustics, sustained television and overlapping conversations may behave differently.','',
        'The detailed reports include per-engine results, clean/noisy splits, ASR-confirmed subsets, median and p90 trigger delay, counts for other negatives, and actual false alarms. '+
        ' · '.join(f'[{names[k]}](reports/results-{k}-final.json)' for k in suites)+'.','']
    (ROOT/'README.md').write_text('\n'.join(text))
if __name__=='__main__':main()
