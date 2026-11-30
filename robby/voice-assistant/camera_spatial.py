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


def angle(a,b):
    return math.degrees(math.acos(float(np.clip(normalized(a)@normalized(b),-1,1))))


def nearest_direction(origin,direction,corners):
    """Closest direction on a rectangular patch. Test four edges and the interior plane hit in 3D."""
    candidates=list(corners)
    for p,q in zip(corners,np.roll(corners,-1,axis=0)):
        u=p-origin;edge=q-p
        a=direction@u;b=direction@edge;c=u@u;d=u@edge;e=edge@edge
        denominator=a*e-b*d
        if abs(denominator)>1e-10:
            t=(b*c-a*d)/denominator
            if 0<t<1:
                candidates.append(p+t*edge)
    if len(origin)==3 and abs(direction[2])>1e-8:
        t=(corners[0][2]-origin[2])/direction[2]
        hit=origin+direction*t
        if t>0 and inside(hit[:2],[*corners.min(0)[:2],*corners.max(0)[:2]]):
            candidates.append(hit)
    valid=[(angle(p-origin,direction),float(np.linalg.norm(p-origin)),p)
           for p in candidates if (p-origin)@direction>1e-7]
    return min(valid,key=lambda c:(round(c[0],6),c[1])) if valid else None


def corners(box):
    x,y,r,b=box
    return np.array([[x,y],[r,y],[r,b],[x,b]],dtype=float)


def pixel_point(p):
    return np.round(p,1).tolist()


def ray_end(origin,direction):
    ranges=[(edge-source)/delta for source,delta in zip(origin,direction)
            if abs(delta)>1e-8 for edge in [1000 if delta>0 else 0]]
    return pixel_point(origin+direction*max(0,min(ranges))) if ranges else pixel_point(origin)


def select_target(cue, candidates, margin, missing):
    candidates.sort(key=lambda c:c["cost"])
    cue["match"]=missing
    if not candidates:
        return
    cue["candidates"]=[{k:v for k,v in c.items() if k!="cost"} for c in candidates[:3]]
    if len(candidates)>1 and candidates[1]["cost"]-candidates[0]["cost"]<margin:
        cue["match"]="ambiguous"
    else:
        cue.update(match="possible_target",target_index=candidates[0]["index"])


def local_z(grid,p):
    if grid is None:
        return None
    values=central_depth(grid,[*np.maximum(0,p-12),*np.minimum(1000,p+12)])
    if values is not None and values[2]-values[0]<=max(.28,.4*values[1]):
        return values[1]


def match_hand(hand,objects,grid,aspect,fov=65):
    if hand["status"] not in ("pointing","foreshortened"):
        return
    pts=np.array(hand["points"]);tip=pts[8];scale=np.array([1.,aspect])
    world=hand.get("world_direction")
    lens_angle=angle(world,-camera_ray(tip,aspect,fov)) if world is not None else 180
    if world is not None:
        hand["camera_offset_deg"]=round(lens_angle,1)
    if hand["status"]=="foreshortened" or lens_angle<=12:
        hand["match"]="toward_camera" if lens_angle<=12 else "near_camera" if lens_angle<=23 else "direction_only"
        return
    direction=normalized((tip-(.65*pts[6]+.35*pts[5]))*scale)
    hand["ray_end"]=ray_end(tip,direction/scale)
    z=local_z(grid,tip)
    ranked=[]
    for i,obj in targets(objects,pts[0]):
        box=obj["box"]
        if obj.get("role")=="person" and inside(pts[5],box):
            continue
        if inside(tip,box):
            if obj.get("role") not in ("surface","object"):
                continue
            # A foreground fingertip can also visually overlap a distant object.
            if z and obj.get("depth_z_m") and abs(z-obj["depth_z_m"])>.22+.18*z:
                continue
            ranked.append(dict(index=i,method="fingertip_overlap",angle_deg=0.,point=pixel_point(tip),cost=-3.))
            continue
        hit=nearest_direction(tip*scale,direction,corners(box)*scale)
        if hit is None:
            continue
        error,along,point=hit
        if error>9:
            continue
        ranked.append(dict(index=i,method="ray_crossing" if error<.01 else "near_ray",angle_deg=round(error,1),
                           point=pixel_point(point/scale),cost=error+.008*along))
    select_target(hand,ranked,1.6,"near_camera" if lens_angle<=23 else "no_visible_target")


def match_gaze(face,objects,grid,aspect,fov):
    if face["status"]!="direction":
        return
    v=normalized(np.asarray(face["vector"]));o=np.array(face["origin"])
    offset=angle(v,np.array([0.,0.,-1.]))
    face["camera_offset_deg"]=round(offset,1)
    eye_ray=camera_ray(o,aspect,fov)
    forward=normalized(eye_ray);right=normalized(np.cross([0.,1.,0.],forward));down=np.cross(forward,right)
    gaze=normalized(right*v[0]-down*v[1]+forward*v[2])
    # Differentiate perspective projection at the eye, even when depth is missing.
    tangent=(gaze[:2]-eye_ray[:2]*gaze[2])/[1.,aspect]
    if offset>12:
        face["ray_end"]=ray_end(o,tangent)
    z=local_z(grid,o)
    ranked=[]
    if z is not None:
        eye=eye_ray*z
        for i,obj in targets(objects,o):
            depth=obj.get("depth_z_m")
            if not depth or obj.get("depth_mixed") or inside(o,obj["box"]):
                continue
            patch=np.stack([camera_ray(p,aspect,fov)*depth for p in corners(obj["box"])])
            hit=nearest_direction(eye,gaze,patch)
            if hit is None:
                continue
            error,metres,point=hit
            # Inside the camera cone, an object must be closer than the eye and beat the lens in angle.
            tolerance=4 if offset<=12 else min(16,offset-4) if offset<=22 else 16
            if metres<.08 or error>tolerance or (offset<=22 and depth>=.9*z):
                continue
            uv=(point[:2]/point[2]/(camera_ray([1000,1000],aspect,fov)[:2])+1)*500
            ranked.append(dict(index=i,method="depth_ray_crossing" if error<.01 else "near_depth_ray",
                               angle_deg=round(error,1),point=pixel_point(uv),cost=error))
    fallback=("toward_camera" if offset<=12 else "near_camera" if offset<=22
              else "direction_only" if z is None else "no_visible_target")
    select_target(face,ranked,4.,fallback)


def describe_cues(payload,objects):
    groups={}
    for kind,items in (("Gaze",payload.get("faces",[])),("Hand",payload.get("hands",[]))):
        for number,cue in enumerate(items,1):
            origin=cue["origin"] if kind=="Gaze" else cue["points"][0]
            owners=[i for i,obj in enumerate(objects) if obj.get("role")=="person" and
                    obj.get("distance_basis")!="image_surface" and inside(origin,obj["box"])]
            label=f"{kind} {number}"
            if len(owners)==1:
                owner=owners[0];cue["person_index"]=owner
                label+=f" (person in box {owner+1})"
                groups.setdefault(owner,[]).append((kind,number,cue))
            match=cue.get("match")
            if match=="possible_target":
                c=cue["candidates"][0];name=objects[c["index"]]["name"]
                reason={"fingertip_overlap":"the fingertip overlaps the box in the photo",
                        "ray_crossing":"the extended finger line crosses the box",
                        "depth_ray_crossing":"the gaze ray crosses the box at its estimated depth"}.get(c["method"])
                if reason is None:
                    reason=f'the closest box direction is {c["angle_deg"]:.1f}° from the estimated ray'
                message=f'possibly {"looking" if kind=="Gaze" else "pointing"} at {name} (box {c["index"]+1}). Evidence: {reason}.'
            elif match=="ambiguous":
                first,second=cue["candidates"][:2]
                message=f'ambiguous between {objects[first["index"]]["name"]} and {objects[second["index"]]["name"]}.'
            elif match in ("near_camera","toward_camera"):
                desc="toward the lens" if match=="toward_camera" else "near the lens, possibly past the camera"
                message=f'{desc} (estimated offset {cue["camera_offset_deg"]:.1f}°).'
            else:
                message={"no_visible_target":"no supported object along this direction in the photo.",
                         "direction_only":"target unresolved from this view."}.get(match,
                         "no clear pointing gesture." if kind=="Hand" else "eye direction unresolved.")
            cue["statement"]=f"{label} — {message}"
    payload["agreements"]=[]
    for person,items in groups.items():
        eyes=[(n,c) for k,n,c in items if k=="Gaze"]
        if len(eyes)!=1:
            continue
        number,face=eyes[0]
        for kind,n,hand in items:
            if kind=="Hand" and face.get("target_index") is not None and face["target_index"]==hand.get("target_index"):
                i=face["target_index"]
                payload["agreements"].append(dict(person_index=person,target_index=i,face=number,hand=n,
                    statement=f'Gaze {number} and hand {n} both suggest {objects[i]["name"]} for the person in box {person+1}.'))


def check_box_units(objects, faces, hands):
    """Some providers mix percentages with 0–1000 boxes. Require independent landmark evidence."""
    votes={};repairs=[];already_valid=False
    def scaled(box,factors):
        return [b*factors[i%2] for i,b in enumerate(box)]
    for obj in objects:
        box=obj["box"]
        if min(box[2:])>100:continue
        name=obj["name"].casefold()
        if any(token in name for token in ("hand","händ","finger","daumen","faust","thumb","fist")):
            anchors=[hand["points"][9] for hand in hands]
        elif obj.get("role")=="person" or any(token in name for token in ("gesicht","kopf","face","head")):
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
        match_hand(hand,objects,grid,aspect,fov)
    for face in local.get("faces",[]):
        match_gaze(face,objects,grid,aspect,fov)
    describe_cues(payload,objects)
    payload.update(status="partial" if "depth_error" in local or "people_error" in local else "ready",fov_deg=fov)
    result["spatial"]=payload
