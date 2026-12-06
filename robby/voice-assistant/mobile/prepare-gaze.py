"""Provision only MediaPipe assets used by the local mobile eye tracker."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import tempfile

root=Path(__file__).resolve().parents[1]/'static/deps'
required={'mediapipe-vision-0.10.21.js','face_landmarker.task','mediapipe-LICENSE.txt',
          'wasm/vision_wasm_nosimd_internal.js','wasm/vision_wasm_nosimd_internal.wasm'}
manifest={r['file']:r for r in json.loads((root/'assets-manifest.json').read_text())}
for file in sorted(required):
    info=manifest[file]
    target=root/file
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==info['sha256']:
        continue
    target.parent.mkdir(parents=True,exist_ok=True)
    with urlopen(info['source'],timeout=60) as response:
        payload=response.read(info['bytes']+1)
    if hashlib.sha256(payload).hexdigest()!=info['sha256']:
        raise ValueError(f'Gaze asset digest mismatch for {file}')
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
        out.write(payload)
    Path(out.name).replace(target)
