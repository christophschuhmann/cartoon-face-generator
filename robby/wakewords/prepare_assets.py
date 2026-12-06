"""Fetch the pinned Whisper initialization or ONNX Runtime Web used in the published tests."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WHISPER = "https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"
FILES = {
    "browser": [
        ("ort-web/ort.min.js", ORT + "ort.min.js", "be6e560b64c03c99252eedc0e1989e9e51e44d9f191e7655c9bf011bf9f576c8"),
        ("ort-web/ort-wasm-simd-threaded.mjs", ORT + "ort-wasm-simd-threaded.mjs", "745eb7c0ce6f18a6aa521971b2877babc7ffb27eecb58ab3bc6e5ef4692672e8"),
        ("ort-web/ort-wasm-simd-threaded.wasm", ORT + "ort-wasm-simd-threaded.wasm", "207d02be4591c156b0a98f024f3d58005b5b04c92274d759fb390338c63559ea"),
    ],
    "whisper": [
        ("whisper/config.json", WHISPER + "config.json", "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98"),
        ("whisper/preprocessor_config.json", WHISPER + "preprocessor_config.json", "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
        ("whisper/model.safetensors", WHISPER + "model.safetensors", "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395"),
    ],
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(root, name, url, expected):
    target = root / name
    if target.is_file() and digest(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with urlopen(url, timeout=90) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if digest(temp) != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=FILES)
    parser.add_argument("--root", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    for entry in FILES[args.group]:
        fetch(args.root, *entry)
        print("Verified", entry[0])
