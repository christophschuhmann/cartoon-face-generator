"""Local persistent still-image worker. stdout is a bounded JSON-lines protocol; photos live in memory."""
import base64
import io
import json
import math
import os
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import openvino as ov
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("ROBBY_SPATIAL_ASSETS", Path.home()/".cache/robby-camera-spatial"))
MIB = 1024 ** 2
clock = time.perf_counter


def millis(start):
    return round(1000*(clock()-start), 1)


def image1000(points, w, h):
    return np.round(np.asarray(points) / [w,h] * 1000, 1).tolist()


def unit(x):
    return x / max(1e-8, np.linalg.norm(x))


def pointing(world, xy):
    def extension(start):
        points = world[start:start+4]
        return np.linalg.norm(points[-1]-points[0]) / max(1e-7,np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
    straight = [extension(i) for i in (5,9,13,17)]
    index = straight[0] > .93 and sum(x < .87 for x in straight[1:]) >= 2 and straight[1] < .91
    if not index:
        return "no_pointing"
    # A finger pointing along the optical axis has an unreliable 2-D projected direction.
    length = np.linalg.norm(xy[8]-xy[5])
    return "pointing" if length > .35*np.linalg.norm(xy[5]-xy[17]) else "foreshortened"


class People:
    def __init__(self):
        opts = mp.tasks.BaseOptions
        v = mp.tasks.vision
        self.hand = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            opts(model_asset_path=str(ASSETS/"hand_landmarker.task")),num_hands=6,min_hand_detection_confidence=.42))
        self.face = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            opts(model_asset_path=str(ROOT/"static/deps/face_landmarker.task")),num_faces=6,min_face_detection_confidence=.45))
        self.detector=cv2.FaceDetectorYN.create(str(ASSETS/"yunet.onnx"),"",(640,640),score_threshold=.84)
        core=ov.Core()
        config={"INFERENCE_NUM_THREADS":2, "NUM_STREAMS":"1"}
        self.head=core.compile_model(str(ASSETS/"head-pose-estimation-adas-0001.xml"),"CPU",config)
        self.eyes=core.compile_model(str(ASSETS/"gaze-estimation-adas-0002.xml"),"CPU",config)

    @staticmethod
    def crop(image, center, side, size):
        side=max(2,round(side))
        patch=cv2.getRectSubPix(image,(side,side),tuple(map(float,center)))
        return cv2.resize(patch,(size,size)).transpose(2,0,1)[None].astype(np.float32)

    def gaze(self,image,xy):
        h,w=image.shape[:2]
        low=xy.min(0); high=xy.max(0); center=(high+low)/2
        # The Intel reference labels the image-left eye "left" (landmarks 0/1).
        eye_pairs=[(33,133,159,145),(362,263,386,374)]
        eyes=sorted([(xy[[a,b]].mean(0),np.linalg.norm(xy[a]-xy[b]),
                      np.linalg.norm(xy[c]-xy[d])/max(1,np.linalg.norm(xy[a]-xy[b]))) for a,b,c,d in eye_pairs],
                    key=lambda entry:entry[0][0])
        origin=(eyes[0][0]+eyes[1][0])/2
        res={"origin":image1000(origin,w,h),"box":image1000([low,high],w,h),"status":"uncertain"}
        if min(e[1] for e in eyes)<6 or min(e[2] for e in eyes)<.11 or (xy<0).any() or (xy>[w,h]).any():
            return res
        head=self.head([self.crop(image,center,max(high-low)*1.16,60)])
        angles=np.array([head[self.head.output('angle_'+name+'_fc')].item() for name in ('y','p','r')],np.float32)
        if abs(angles[0])>70 or abs(angles[1])>55:
            return res
        inputs={"head_pose_angles":angles[None]}
        for key,(position,width,_) in zip(("left_eye_image","right_eye_image"),eyes):
            inputs[key]=self.crop(image,position,1.8*width,60)
        vector=unit(self.eyes(inputs)[self.eyes.output(0)].reshape(3))
        res.update(vector=np.round(vector.astype(float),4).tolist(),status="direction")
        return res

    def __call__(self,rgb):
        t=clock();h,w=rgb.shape[:2]
        image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        def locate(tile,left,top):
            th,tw=tile.shape[:2]
            detected=self.face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(tile)))
            return [np.array([(left+p.x*tw,top+p.y*th) for p in lm]) for lm in detected.face_landmarks]
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        scale=min(1.,800/max(w,h));small=cv2.resize(bgr,(round(w*scale),round(h*scale)))
        self.detector.setInputSize((small.shape[1],small.shape[0]))
        _,detections=self.detector.detect(small)
        faces=[]
        if detections is not None:
            for row in sorted(detections,key=lambda row:row[2]*row[3],reverse=True)[:6]:
                x,y,fw,fh=row[:4]/scale
                left,top=max(0,int(x-.48*fw)),max(0,int(y-.45*fh))
                right,bottom=min(w,math.ceil(x+1.48*fw)),min(h,math.ceil(y+1.45*fh))
                if min(fw,fh)<9 or right<=left or bottom<=top:continue
                marks=locate(rgb[top:bottom,left:right],left,top)
                mid=np.array([x+fw/2,y+fh/2])
                if marks:
                    lm=min(marks,key=lambda p:np.linalg.norm(p[1]-mid))
                    if np.linalg.norm(lm[1]-mid)<max(fw,fh)*.65:
                        faces.append(self.gaze(bgr,lm));continue
                eyes=row[4:8].reshape(2,2).mean(0)/scale
                faces.append({"origin":image1000(eyes,w,h),"box":image1000([[x,y],[x+fw,y+fh]],w,h),"status":"uncertain"})
        else:
            faces=[self.gaze(bgr,xy) for xy in locate(rgb,0,0)]
        face_ms=millis(t);t=clock()
        hands=[]
        found=self.hand.detect(image)
        for marks,world in zip(found.hand_landmarks,found.hand_world_landmarks):
            xy=np.array([[p.x*w,p.y*h] for p in marks])
            xyz=np.array([[p.x,p.y,p.z] for p in world])
            hands.append({"points":image1000(xy,w,h),"status":pointing(xyz,xy),
                          "world_direction":np.round(unit(xyz[8]-(.65*xyz[6]+.35*xyz[5])),4).tolist()})
        return {"faces":faces,"hands":hands,"gaze_ms":face_ms,"hands_ms":millis(t)}


class Depth:
    def __init__(self):
        self.models={};self.on_gpu=None
        self.allow_gpu=False
        visible=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
        if not visible or os.getenv("ROBBY_SPATIAL_DEVICE")=="cpu":
            return
        try:
            # Query the physical card before allocating the CUDA context on a busy training machine.
            free=subprocess.check_output(["nvidia-smi","-i",visible,"--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"],text=True,timeout=3)
            if int(free.strip())>=2200 and torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(min(1,512*MIB/torch.cuda.get_device_properties(0).total_memory))
                self.allow_gpu=True
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError):
            pass

    def __call__(self,rgb,domain):
        if domain not in ("indoor","outdoor"):
            raise ValueError("Unknown metric model")
        if domain not in self.models:
            path=ASSETS/domain
            self.models[domain]=(AutoImageProcessor.from_pretrained(path,local_files_only=True),
                AutoModelForDepthEstimation.from_pretrained(path,local_files_only=True).eval())
        processor,model=self.models[domain]
        use_gpu=self.allow_gpu and torch.cuda.mem_get_info()[0] >= (1500 if self.on_gpu else 1950)*MIB
        if self.on_gpu and (not use_gpu or self.on_gpu!=domain):
            self.models[self.on_gpu][1].to(device="cpu",dtype=torch.float32)
            self.on_gpu=None;torch.cuda.empty_cache()
        h,w=rgb.shape[:2]
        resize=min(518/min(w,h),784/max(w,h))
        size=tuple(max(14,round(x*resize/14)*14) for x in (w,h))
        inp=processor(images=Image.fromarray(rgb).resize(size,Image.Resampling.BICUBIC),do_resize=False,return_tensors="pt").pixel_values
        def forward(device):
            dtype=torch.float16 if device=="cuda" else torch.float32
            model.to(device=device,dtype=dtype)
            with torch.inference_mode():
                return model(inp.to(device=device,dtype=dtype)).predicted_depth[0].float().cpu().numpy()
        if use_gpu:
            try:
                depths=forward("cuda");self.on_gpu=domain
            except torch.cuda.OutOfMemoryError:
                use_gpu=False
        if not use_gpu:
            depths=forward("cpu")
            if self.allow_gpu:
                self.on_gpu=None;torch.cuda.empty_cache()
        # Lossless PNG with millimetre units; only crosses the local child-process pipe.
        small=cv2.resize(depths,(max(12,round(240*w/max(w,h))),max(12,round(240*h/max(w,h)))),interpolation=cv2.INTER_AREA)
        grid=np.nan_to_num(small,nan=0.,posinf=0.,neginf=0.)
        # 2 mm steps also cover the outdoor model's 80 m range.
        _,png=cv2.imencode('.png',np.clip(np.rint(grid*500),0,65535).astype(np.uint16))
        return {"grid":base64.b64encode(png).decode(),"device":"cuda" if use_gpu else "cpu","domain":domain}


class Worker:
    def __init__(self):
        torch.set_num_threads(3);cv2.setNumThreads(1)
        self.depth=Depth();self.people=People()
        self.pool=ThreadPoolExecutor(max_workers=1)

    def run(self,jpeg,domain):
        t=clock();rgb=np.array(Image.open(io.BytesIO(jpeg)).convert("RGB"))
        future=self.pool.submit(self.people,rgb)
        start=clock()
        try:
            result=self.depth(rgb,domain)
        except Exception as e:
            result={"domain":domain,"depth_error":type(e).__name__}
        result["depth_ms"]=millis(start)
        try:
            result.update(future.result())
        except Exception as e:
            result.update(faces=[],hands=[],people_error=type(e).__name__)
        result.update(width=rgb.shape[1],height=rgb.shape[0],local_ms=millis(t))
        return result


if __name__=="__main__":
    worker=Worker()
    for line in sys.stdin.buffer:
        try:
            req=json.loads(line)
            out=worker.run(base64.b64decode(req["photo"],validate=True),req["domain"])
        except Exception as e:
            out={"error":type(e).__name__}
        print(json.dumps(out,allow_nan=False),flush=True)
