import io
import json

from PIL import Image
import pytest

from camera_captions import parse_reply, prepare_image


def obj(**changes):
    return {"name": "Tasse", "caption": "Eine weiße Tasse auf dem Tisch.", "box": [100, 200, 700, 950],
            "distance_m": 0.4, **changes}


def test_box_axes_distance_and_raw_fence():
    payload = {"scene": "Kaffee auf dem Tisch.", "objects": [obj(), obj(distance_m=None)]}
    result = parse_reply('```json\n' + json.dumps(payload) + '\n```')
    assert result == {**payload, "omitted": 0}


def test_invalid_objects_do_not_hide_valid_siblings():
    objects = [obj(box=[2, -1, 8, 10]), obj(box=[800, 5, 2, 9]), {}, obj(distance_m=-4)]
    result = parse_reply(json.dumps({"scene": "Zimmer.", "objects": objects}))
    assert result["omitted"] == 3 and result["objects"] == [obj(distance_m=None)]


def test_empty_scene_and_invalid_response():
    assert parse_reply('{"scene":"Nebel.","objects":[]}')["objects"] == []
    for raw in ("Free text", "[]", '{"scene":"OK"}', '{"scene":null,"objects":[]}'):
        with pytest.raises(ValueError):
            parse_reply(raw)


def image_bytes(fmt, size=(128, 96)):
    output = io.BytesIO()
    image = Image.new("RGB", size, "#dd8033")
    metadata = image.getexif()
    metadata[270] = "test-private-metadata"
    image.save(output, format=fmt, exif=metadata.tobytes())
    return output.getvalue()


def test_only_bounded_jpeg_sent_without_metadata():
    original = image_bytes("JPEG")
    assert b"test-private-metadata" in original
    cleaned = prepare_image(original)
    with Image.open(io.BytesIO(cleaned)) as im:
        assert im.size == (128, 96) and not im.getexif()
    for data in [image_bytes("PNG"), image_bytes("JPEG", (1610, 100))]:
        with pytest.raises(ValueError):
            prepare_image(data)
