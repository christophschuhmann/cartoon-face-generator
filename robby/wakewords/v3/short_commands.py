"""Google mini Speech Commands: real speakers saying only one word, never a positive."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen
import soundfile as sf
from common import WORK

URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"


def main():
    archive = WORK / "mini_speech_commands.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".partial")
        with urlopen(URL, timeout=120) as r, tmp.open("wb") as out:
            shutil.copyfileobj(r, out)
        tmp.replace(archive)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    if checksum != "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0":
        raise ValueError("Unexpected mini Speech Commands archive checksum")
    print("sha256", checksum, flush=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            p = Path(name)
            if (
                p.suffix != ".wav"
                or p.parts[0] != "mini_speech_commands"
                or p.parent.name not in ("go", "stop", "no", "yes")
            ):
                continue
            word = p.parent.name
            voice = p.stem.split("_nohash_")[0]
            bucket = (
                int.from_bytes(hashlib.sha256(voice.encode()).digest()[:4], "big") % 100
            )
            split = "train" if bucket < 72 else "val" if bucket < 84 else "test"
            uid = "human-" + word + "-" + p.stem
            dst = WORK / "real-words" / word / (uid + ".flac")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                x, sr = sf.read(io.BytesIO(z.read(name)), dtype="int16")
                assert sr == 16000
                sf.write(dst, x, sr, format="FLAC")
            rows.append(
                dict(
                    id=uid,
                    voice="gsc:" + voice,
                    lang="en",
                    phrase=word,
                    engine="speech-commands",
                    group="other",
                    split=split,
                    file=str(dst),
                )
            )
    assert len(rows) == 4000
    (WORK / "real-words.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), flush=True)


if __name__ == "__main__":
    main()
