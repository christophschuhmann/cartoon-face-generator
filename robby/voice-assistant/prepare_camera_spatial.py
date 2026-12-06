"""Fetch pinned local camera assets into the worker cache, verify digests and publish atomically."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ASSETS=Path(os.environ.get("ROBBY_SPATIAL_ASSETS",Path.home()/".cache/robby-camera-spatial"))
OMZ="https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
DEPTH={
    "Indoor":("8078d68a9c75a972131914f6afd0c1723be0da7f","0b1d9fc591693d16b864249a9cfcf5264c8c00be999c1643fa1c64dc105d55f8","e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3"),
    "Outdoor":("fd2c22027eaf20374204f14099b8341e1925ad39","3417ccb9df6fafe7e03c46583db7185d15e8ad4f5bbbdd28295bb06cfb132b48","ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124"),
}

def fetch(path,url,digest):
    path.parent.mkdir(exist_ok=True,parents=True)
    def matches(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==digest
    if path.is_file() and matches(path):return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
        temp=Path(out.name)
    try:
        with urllib.request.urlopen(url,timeout=90) as source,temp.open("wb") as target:
            shutil.copyfileobj(source,target)
        if not matches(temp):raise ValueError(f"Unexpected SHA-256 for {path.name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

if __name__=="__main__":
    for domain,(rev,conf,model) in DEPTH.items():
        base=f"https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-{domain}-Small-hf/resolve/{rev}"
        for name,digest in (("config.json",conf),("model.safetensors",model),
                            ("preprocessor_config.json","533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063")):
            fetch(ASSETS/domain.lower()/name,base+"/"+name,digest)
    for name,xml,weights in (
        ("head-pose-estimation-adas-0001","7a00509b02c15371c8156b848daf2825a061488b6f1b257ccbb648596c0a1ef3","035c41b04268c4541fc0d7fc4a131070bc2d424324ad8e1163f83953ee8bb0b1"),
        ("gaze-estimation-adas-0002","bc94af22a5185271fbb4b66fd26b6eadead6a2c07f40e063fdeb7bcb22deb84d","780f9b184f91967c0fb6a925d6f7b8841931d52e44cfab60e3cce3560072b2d6")):
        for ext,digest in (("xml",xml),("bin",weights)):
            filename=name+"."+ext
            fetch(ASSETS/filename,f"{OMZ}/{name}/FP16/{filename}",digest)
    fetch(ASSETS/"yunet.onnx","https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
          "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")
    fetch(ASSETS/"hand_landmarker.task","https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1")
    fetch(Path(__file__).parent/"static/deps/face_landmarker.task","https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
    print("Local camera assets verified.")
