"""Portable PCM ONNX. Store large constants as binary16 and cast to FP32 on model load."""

import hashlib
import json
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch
from generate import HERE, WORK
from network import KeywordNet, PCMModel


def pack_weights(tmp, dst):
    proto = onnx.load(tmp)
    nodes = []
    for tensor in proto.graph.initializer:
        x = numpy_helper.to_array(tensor)
        # Keep the spectral projection and mel bank exactly as trained.
        if x.dtype != np.float32 or x.size < 512 or tensor.name in ["fft", "bank"]:
            continue
        name = tensor.name
        packed = name + ".half"
        tensor.CopyFrom(numpy_helper.from_array(x.astype(np.float16), packed))
        nodes.append(
            helper.make_node("Cast", [packed], [name], to=onnx.TensorProto.FLOAT)
        )
    old = list(proto.graph.node)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes + old)
    onnx.checker.check_model(proto)
    onnx.save(proto, dst)


def main(out_dir):
    conf = json.loads((out_dir / "config.json").read_text())
    key = conf["checkpoint"]
    model = KeywordNet(int(key[5])).eval()
    model.load_state_dict(
        torch.load(WORK / (key + ".pt"), weights_only=True, map_location="cpu")
    )
    model.half().float()
    wrapper = PCMModel(model).eval()
    dst = out_dir / "wakewords.onnx"
    tmp = WORK / (key + "-float.onnx")
    torch.onnx.export(
        wrapper,
        torch.zeros(1, 32000),
        str(tmp),
        opset_version=17,
        dynamo=False,
        input_names=["pcm"],
        output_names=["scores"],
    )
    pack_weights(tmp, dst)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(dst), opt, providers=["CPUExecutionProvider"])
    torch.set_num_threads(2)
    from data import originals
    from panels import wave
    from network import Spectrum

    rng = np.random.default_rng(43310)
    maxerr = 0.0
    rows = originals("val")
    for idx in rng.choice(len(rows), 32, replace=False):
        x, end = wave((rows[idx], "mixed"), "val")
        stop = min(len(x), max(32000, int((end + 0.15) * 16000)))
        x = x[stop - 32000 : stop].copy()[None]
        pred = sess.run(None, {"pcm": x})[0]
        with torch.no_grad():
            ref = model(Spectrum()(torch.from_numpy(x))).softmax(-1)[:, 1:3].numpy()
        maxerr = max(maxerr, float(np.abs(pred - ref).max()))
    assert maxerr < 0.005, maxerr
    conf.update(
        sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        bytes=dst.stat().st_size,
        export_max_abs_error=maxerr,
    )
    (out_dir / "config.json").write_text(
        json.dumps(conf, ensure_ascii=False, indent=2) + "\n"
    )
    print(conf, flush=True)


if __name__ == "__main__":
    main(HERE)
    main(HERE / "alternate")
