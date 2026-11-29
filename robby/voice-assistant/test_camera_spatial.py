import base64
import io

import numpy as np
from PIL import Image
from camera_spatial import attach_spatial, match_hand, match_gaze


def detection(name,role,box,**extra):
    return {"name":name,"role":role,"box":box,"distance_m":7.,**extra}


def test_depth_is_metric_and_printed_subject_uses_its_surface():
    grid=np.full((100,120),1000,dtype=np.uint16)
    output=io.BytesIO();Image.fromarray(grid).save(output,format="PNG")
    local=dict(grid=base64.b64encode(output.getvalue()),width=600,height=500,hands=[],faces=[])
    objects=[detection("Poster","surface",[400,350,600,650]),
             detection("Motiv","person",[420,390,485,500],distance_basis="image_surface",surface_index=0)]
    result={"objects":objects};attach_spatial(result,local,65)
    assert objects[0]["distance_m"]==objects[1]["distance_m"]==2
    assert objects[0]["caption_distance_m"]==7 and objects[0]["distance_source"]=="metric_depth"
    assert not result["spatial"].get("grid")


def test_hand_ray_ignores_own_body_and_abstains_on_overlapping_candidates():
    points=[[300,500]]*21;points[8]=[400,500]
    hand={"points":points,"status":"pointing"}
    boxes=[detection("Körper","person",[0,100,550,900]),detection("Buch","object",[500,400,600,600])]
    match_hand(hand,boxes,None,1);assert hand["target_index"]==1
    hand.pop("target_index");boxes.append(detection("Tasse","object",[505,405,610,580]))
    match_hand(hand,boxes,None,1);assert hand["match"]=="ambiguous" and "target_index" not in hand


def test_gaze_to_camera_and_direction_without_depth():
    face={"status":"direction","vector":[0.,0.,-1.],"origin":[350,200]}
    match_gaze(face,[],None,1,65);assert face["match"]=="toward_camera"
    face["vector"]=[.86,-.2,-.46]
    match_gaze(face,[],None,1,65);assert face["match"]=="direction_only"


def test_mixed_unit_repair_requires_independent_landmark_support():
    from camera_spatial import check_box_units
    faces=[{"origin":[510,230]}];hands=[{"points":[[800,250]]*21}]
    boxes=[detection("Frau","person",[10,5,85,98]),detection("Hand","body_part",[73,11,87,35]),
           detection("Wand","background",[0,0,1000,1000])]
    check_box_units(boxes,faces,hands)
    assert boxes[0]["box"]==[100,50,850,980] and boxes[1]["box"]==[730,110,870,350]
    assert boxes[2]["box"]==[0,0,1000,1000]
    tiny=detection("Gesicht","person",[12,15,40,45])
    check_box_units([tiny],[{"origin":[28,32]}],[])
    assert "box_correction" not in tiny


def test_horizontal_only_percent_box_keeps_correct_vertical_axis():
    from camera_spatial import check_box_units
    boxes=[detection("Person","person",[13,4,66,998]),detection("Daumen","body_part",[52,480,72,770])]
    check_box_units(boxes,[{"origin":[460,265]}],[{"points":[[600,590]]*21}])
    assert boxes[0]["box"]==[130,4,660,998]
    assert boxes[1]["box"]==[520,480,720,770]
