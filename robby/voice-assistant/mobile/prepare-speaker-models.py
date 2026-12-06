"""Install the two pinned, hash-checked browser CPU models into the static asset tree."""
from pathlib import Path
import hashlib
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / 'static' / 'speaker-models'
ASSETS = {
    'silero_vad.onnx': (
        'https://raw.githubusercontent.com/snakers4/silero-vad/066409f3d9db45a30d21dfcbf9147826ffdd7052/src/silero_vad/data/silero_vad_16k_op15.onnx',
        '7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49'),
    'wespeaker_uint8.onnx': (
        'https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/6a61a1833ff2583aabeba044f5c8221f00b67ceb/onnx/model_quantized.onnx',
        'f73f647730ae440ae411c2241290f42ff5b2106dd3176c897fe6fbb1950d5393')
}

def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name,(url,expected) in ASSETS.items():
        dest = ROOT / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            continue
        with urlopen(url, timeout=60) as response:
            data = response.read(16 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Checksum failed for {name}')
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as temp:
            temp.write(data)
        saved = Path(temp.name)
        try:
            saved.chmod(0o644)
            saved.replace(dest)
        finally:
            saved.unlink(missing_ok=True)
        print(f'Installed {name}')

if __name__ == '__main__':
    main()
