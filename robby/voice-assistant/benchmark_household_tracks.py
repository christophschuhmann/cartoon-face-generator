"""Stream synthetic household mixtures through Robby's real Nemotron diarizer and ECAPA on CPU."""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch

import diarization_service as diar
from benchmark_household_identity import read_clip, rms
from speaker_teacher import EcapaTeacher


async def run(folder):
    app = {}
    await diar.load(app)
    teacher = EcapaTeacher(device="cpu")
    names = ["christoph", "selma", "robert"]
    refs = np.stack([teacher.embed(read_clip(folder, name + "-intro")) for name in names])
    tv = read_clip(folder, "background")
    rows = []
    try:
        for name, clip in zip(names, ["christoph-followup", "selma-followup-clear", "robert-followup"]):
            target = read_clip(folder, clip)
            for condition in ("staggered", "overlap throughout"):
                # The talker is new to this stream; reference clips never enter the diarizer.
                start = 16000
                mixture = np.zeros(start + len(target) + 32000, np.float32)
                bg = np.resize(tv, len(mixture))
                bg *= rms(target) / rms(bg[start:start+len(target)]) * 10**(.3)
                if condition == "staggered":
                    bg[start:start+min(24000,len(target))] = 0
                mixture[:] = bg
                mixture[start:start+len(target)] += target
                stream = diar.Stream()
                # Drain the last chunk with silence and retain only frames inside the real scene.
                signal = np.r_[mixture, np.zeros(16000,np.float32)]
                probs = []
                for offset in range(0, len(signal), 5120):
                    probs.extend(stream.feed(signal[offset:offset+5120])["probabilities"])
                probs = np.array(probs)[:len(mixture)//160]
                tracks = []
                for slot in range(probs.shape[1]):
                    rival = np.delete(probs,slot,axis=1).max(axis=1)
                    mask = (probs[:,slot] >= .7) & (rival <= .25)
                    runs = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
                    spans = [mixture[a*160:b*160] for a,b in runs if b-a>=28]
                    exclusive = np.concatenate(spans) if spans else np.array([])
                    if len(exclusive)<16000:
                        continue
                    scores = refs @ teacher.embed(exclusive[:3*16000])
                    i,j = np.argsort(-scores)[:2]
                    label = names[i] if scores[i]>=.32 and scores[i]-scores[j]>=.08 else "unknown"
                    tracks.append({"slot":slot,"seconds":round(len(exclusive)/16000,2),"label":label,
                                   "cosine":round(float(scores[i]),4), "margin":round(float(scores[i]-scores[j]),4)})
                rows.append({"target":name,"condition":condition,"tracks":tracks,
                             "identified":any(t["label"]==name for t in tracks)})
    finally:
        await diar.cleanup(app)
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures",type=Path)
    args=parser.parse_args()
    print(json.dumps(asyncio.run(run(args.fixtures)), indent=2))
