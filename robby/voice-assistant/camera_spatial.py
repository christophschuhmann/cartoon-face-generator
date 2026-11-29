"""Join standalone metric depth and human cues to the captioner's object boxes."""
import asyncio
import base64
import io
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent


class SpatialClient:
    def __init__(self):
        self.lock=asyncio.Lock()
        self.process=None

    async def close(self):
        if self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        self.process=None

    async def analyze(self,photo,domain):
        async with self.lock:
            try:
                if self.process is None or self.process.returncode is not None:
                    default=ROOT.parent/"camera-spatial-env/bin/python"
                    python=os.getenv("ROBBY_SPATIAL_PYTHON",str(default) if default.is_file() else sys.executable)
                    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"3","HF_HUB_OFFLINE":"1"}
                    if "ROBBY_SPATIAL_CUDA" in env:
                        env["CUDA_VISIBLE_DEVICES"]=env["ROBBY_SPATIAL_CUDA"]
                    self.process=await asyncio.create_subprocess_exec(python,"-u",str(ROOT/"camera_spatial_worker.py"),
                        env=env,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,limit=512*1024)
                async with asyncio.timeout(35):
                    data=json.dumps({"photo":base64.b64encode(photo).decode(),"domain":domain}).encode()
                    self.process.stdin.write(data+b"\n")
                    await self.process.stdin.drain()
                    return json.loads(await self.process.stdout.readline())
            except asyncio.CancelledError:
                await self.close()
                raise
            except (OSError,ValueError,RuntimeError,TimeoutError):
                await self.close()
                return {"error":"Local spatial worker unavailable"}


def central_depth(grid,box):
    """Median and spread of the central 40% of the box, in axial metres."""
    h,w=grid.shape
    x,y,r,b=np.array(box,dtype=float)*[w/1000,h/1000,w/1000,h/1000]
    dx,dy=.3*(r-x),.3*(b-y)
    crop=grid[max(0,int(y+dy)):min(h,math.ceil(b-dy)),max(0,int(x+dx)):min(w,math.ceil(r-dx))]
    valid=crop[crop>0]
    if valid.size<3 or valid.size<crop.size*.55:
        return None
    return np.percentile(valid,[25,50,75])/500


def center(box):
    return (np.array(box[:2])+box[2:])/2


def inside(p,box):
    return box[0]<=p[0]<=box[2] and box[1]<=p[1]<=box[3]


def camera_ray(uv,aspect,fov):
    x,y=np.array(uv)/500-1
    tan=math.tan(math.radians(fov/2))
    return np.array([x*tan,y*tan*aspect,1.])


def normalized(v):
    return v/max(1e-8,np.linalg.norm(v))


def targets(objects,origin):
    for i,o in enumerate(objects):
        if o.get("role") in ("body_part","background") or o.get("distance_basis")=="image_surface":
            continue
        if inside(origin,o["box"]) and o.get("role") not in ("surface","object"):
            continue
        yield i,o


def choose(cue,ranked,margin):
    ranked.sort()
    if not ranked:
        cue["match"]="no_visible_target"
    elif len(ranked)>1 and ranked[1][0]-ranked[0][0]<margin:
        cue["match"]="ambiguous"
    else:
        cue.update(match="possible_target",target_index=ranked[0][1])


def match_hand(hand,objects,grid,aspect):
    if hand["status"]!="pointing":
        return
    points=np.array(hand["points"]);tip=points[8];base=points[5]
    scale=np.array([1.,aspect]);direction=normalized((tip-base)*scale)
    z=central_depth(grid,[*np.maximum(0,tip-10),*np.minimum(1000,tip+10)]) if grid is not None else None
    hits=[]
    for i,o in targets(objects,points[0]):
        box=np.array(o["box"])
        # Reject the arm, clothing or a person containing the pointing hand.
        if inside(base,box) and o.get("role")=="person":
            continue
        lo,hi=box[:2]*scale,box[2:]*scale
        origin=tip*scale
        if inside(tip,box):
            if o.get("role") in ("surface","object") and (z is None or not o.get("depth_z_m") or
                    abs(z[1]-o["depth_z_m"])<.22+.18*z[1]):
                hits.append((0.,i))
            continue
        # Slab intersection with the forward ray in aspect-corrected image coordinates.
        safe=np.where(np.abs(direction)>1e-8,direction,1e-8)
        t0,t1=(lo-origin)/safe,(hi-origin)/safe
        entry=max(0.,np.minimum(t0,t1).max());exit_=np.maximum(t0,t1).min()
        if exit_>entry and entry<600:
            hits.append((20+entry,i))
    choose(hand,hits,12.)


def match_gaze(face,objects,grid,aspect,fov):
    if face["status"]!="direction":
        return
    v=np.array(face["vector"])
    # The reference implementation maps (0,0,-1) to zero horizontal and vertical gaze angles.
    if -v[2]>math.cos(math.radians(13)):
        face["match"]="toward_camera";return
    o=np.array(face["origin"])
    depth=central_depth(grid,[*np.maximum(o-12,0),*np.minimum(o+12,1000)]) if grid is not None else None
    if depth is None:
        face["match"]="direction_only";return
    eye=camera_ray(o,aspect,fov)*depth[1]
    forward=normalized(eye);right=normalized(np.cross([0.,1.,0.],forward));down=np.cross(forward,right)
    gaze=normalized(right*v[0]-down*v[1]+forward*v[2])
    ranked=[]
    for i,obj in targets(objects,o):
        if not obj.get("depth_z_m") or obj.get("depth_mixed") or inside(o,obj["box"]):
            continue
        x,y,r,b=obj["box"];angles=[]
        for fx,fy in ((.5,.5),(.25,.25),(.75,.25),(.25,.75),(.75,.75)):
            point=[x+(r-x)*fx,y+(b-y)*fy]
            line=camera_ray(point,aspect,fov)*obj["depth_z_m"]-eye
            if np.linalg.norm(line)>.08:
                angles.append(math.degrees(math.acos(np.clip(np.dot(normalized(line),gaze),-1,1))))
        if angles and min(angles)<20:
            ranked.append((min(angles),i))
    choose(face,ranked,5.)


def check_box_units(objects, faces, hands):
    """Some providers mix percentages with 0–1000 boxes. Require independent landmark evidence."""
    votes={};repairs=[];already_valid=False
    def scaled(box,factors):
        return [b*factors[i%2] for i,b in enumerate(box)]
    for obj in objects:
        box=obj["box"]
        if min(box[2:])>100:continue
        name=obj["name"].casefold()
        if any(token in name for token in ("hand","händ","finger","daumen","faust")):
            anchors=[hand["points"][9] for hand in hands]
        elif obj.get("role")=="person" or any(token in name for token in ("gesicht","kopf")):
            anchors=[face["origin"] for face in faces]
        else:
            continue
        if any(inside(p,box) for p in anchors):
            already_valid=True;continue
        possible=[]
        for factors in ((10,1),(1,10),(10,10)):
            candidate=scaled(box,factors)
            if max(candidate)<=1000 and any(inside(p,candidate) for p in anchors):
                possible.append(factors)
        # Only accept a unique smallest correction. Never stretch an already supported axis.
        minimal=[f for f in possible if not any(g!=f and g[0]<=f[0] and g[1]<=f[1] for g in possible)]
        if len(minimal)==1:
            f=minimal[0];repairs.append((obj,f));votes[f]=votes.get(f,0)+1
    if len(votes)==1 and not already_valid:
        f,count=next(iter(votes.items()))
        if count>=2:
            repairs=[(o,f) for o in objects if max(scaled(o["box"],f))<=1000]
    for obj,f in repairs:
        obj["box"]=scaled(obj["box"],f)
        obj["box_correction"]="percent_scale_supported_by_local_landmarks"



def attach_spatial(result,local,fov):
    if not local or "error" in local:
        result["spatial"]={"status":"unavailable"}
        return
    payload=dict(local)
    png=payload.pop("grid",None)
    grid=np.asarray(Image.open(io.BytesIO(base64.b64decode(png)))) if png else None
    aspect=local["height"]/local["width"]
    objects=result["objects"]
    check_box_units(objects,local.get("faces",[]),local.get("hands",[]))
    for obj in objects:
        obj["caption_distance_m"]=obj["distance_m"]
        obj["distance_source"]="caption" if obj["distance_m"] is not None else "unknown"
        if grid is None or obj.get("distance_basis")=="image_surface":
            continue
        values=central_depth(grid,obj["box"])
        if values is None:
            continue
        q1,z,q3=values
        obj.update(depth_z_m=round(z,3),depth_iqr_m=[round(q1,3),round(q3,3)])
        if q3-q1>max(.28,.4*z):
            obj["depth_mixed"]=True
            continue
        obj["distance_m"]=round(float(z*np.linalg.norm(camera_ray(center(obj["box"]),aspect,fov))),3)
        obj["distance_source"]="metric_depth"
    for obj in objects:
        if obj.get("distance_basis")=="image_surface" and "surface_index" in obj:
            parent=objects[obj["surface_index"]]
            for field in ("depth_z_m","depth_iqr_m","depth_mixed","distance_source","distance_m"):
                if field in parent:obj[field]=parent[field]
    for hand in local.get("hands",[]):
        match_hand(hand,objects,grid,aspect)
    for face in local.get("faces",[]):
        match_gaze(face,objects,grid,aspect,fov)
    payload.update(status="partial" if "depth_error" in local or "people_error" in local else "ready",fov_deg=fov)
    result["spatial"]=payload
