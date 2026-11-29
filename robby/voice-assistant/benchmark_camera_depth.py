"""Compare per-box axial depths against registered Redwood sensor depth. Input is Open3D's sample ZIP."""
import argparse
import io
import json
import math
import urllib.request
from zipfile import ZipFile

import numpy as np
from PIL import Image


def run(archive,url):
    errors=[]
    with ZipFile(archive) as seq:
        params=json.loads(seq.read("camera_primesense.json"))
        fov=math.degrees(2*math.atan(params["width"]/(2*params["intrinsic_matrix"][0])))
        for i in range(5):
            frame=f"{i:05}"
            depth=np.array(Image.open(io.BytesIO(seq.read("depth/"+frame+".png"))))/1000
            h,w=depth.shape
            request=urllib.request.Request(url.rstrip("/")+"/camera-captions/analyze?spatial=indoor&fov="+str(fov),
                data=seq.read("color/"+frame+".jpg"),headers={"Content-Type":"image/jpeg"})
            with urllib.request.urlopen(request,timeout=90) as response:r=json.load(response)
            assert r.get("spatial",{}).get("status")=="ready"
            for obj in r["objects"]:
                if obj.get("distance_source")!="metric_depth" or obj.get("distance_basis")=="image_surface":
                    continue
                x,y,right,bottom=np.array(obj["box"])*[w/1000,h/1000,w/1000,h/1000]
                dx=.3*(right-x);dy=.3*(bottom-y)
                center=depth[int(y+dy):math.ceil(bottom-dy),int(x+dx):math.ceil(right-dx)]
                valid=center[center>0]
                if valid.size<3 or valid.size<center.size*.55:continue
                sensor=float(np.median(valid));error=obj["depth_z_m"]-sensor
                errors.append(error)
                print(frame,obj["name"],"model",obj["depth_z_m"],"sensor",round(sensor,3),flush=True)
    if not errors:raise RuntimeError("No comparable boxes")
    print(json.dumps({"frames":5,"compared_boxes":len(errors),"median_abs_error_m":round(float(np.median(np.abs(errors))),3),
        "mean_abs_error_m":round(float(np.mean(np.abs(errors))),3),"signed_mean_error_m":round(float(np.mean(errors)),3)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip");parser.add_argument("--url",default="http://127.0.0.1:8793")
    args=parser.parse_args();run(args.zip,args.url)
