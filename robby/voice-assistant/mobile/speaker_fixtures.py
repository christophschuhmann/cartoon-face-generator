"""Generate the test utterances for smoke_active_speaker.py with Piper."""

import argparse
import wave
from pathlib import Path
from piper import PiperVoice

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("models", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
for model, rows in [
    (
        "kerstin",
        {
            "intro": "Hallo Robby, ich heiße Anna. Erzähl mir bitte eine lange Geschichte über eine kleine Katze und einen alten Baum im Garten.",
            "question": "Ich möchte lieber wissen, wie viel zwei plus zwei ist. Sag mir bitte nur die Zahl.",
            "long": "Erzähl mir eine lange Geschichte über den Mond und die Sterne in zehn Sätzen.",
        },
    ),
    (
        "karlsson",
        {
            "bg": "Wir wollen morgen früh zum Bäcker gehen und ein paar Brötchen kaufen.",
            "stop": "Stopp Robby!",
            "other": "Wie viel ist drei plus fünf? Bitte sag nur die Zahl.",
        },
    ),
]:
    v = PiperVoice.load(next((args.models / model).glob("*.onnx")))
    for filename, s in rows.items():
        with wave.open(str(args.output / (filename + ".wav")), "wb") as f:
            v.synthesize_wav(s, f)
