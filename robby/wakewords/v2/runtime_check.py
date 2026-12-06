"""Measure the shipped graph in Python/CPU and a real, single-thread Chromium/WASM replay."""

import json, mimetypes, shutil, subprocess, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
import soundfile as sf
from generate import HERE, ROOT
from detect_v2 import Listener
from check_browser import PAGE


def play_browser(model_root, src, x):
    resources = {
        "/": (PAGE.encode(), "text/html"),
        "/audio": (x.tobytes(), "application/octet-stream"),
        "/wakewords.js": (src.read_bytes(), "text/javascript"),
    }
    vendor = ROOT.parent / "robo-integration/static/vendor/onnxruntime"
    if not vendor.is_dir():
        vendor = ROOT.parent / "voice-assistant/static/vendor/onnxruntime"
    for path, dir in [
        ("/models/", model_root),
        ("/ort/", vendor),
    ]:
        for f in dir.iterdir():
            if f.suffix in [".onnx", ".js", ".wasm", ".mjs", ".json"] and (
                path == "/ort/" or f.name == "config.json" or f.suffix == ".onnx"
            ):
                resources[path + f.name] = (
                    f.read_bytes(),
                    mimetypes.guess_type(str(f))[0] or "application/octet-stream",
                )
    result = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.partition('?')[0]
            if path not in resources:
                return self.send_error(404)
            data, mime = resources[path]
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/done":
                return self.send_error(404)
            result.update(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(204)
            self.end_headers()
            done.set()

        def log_message(self, *a):
            pass

    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        tempfile.TemporaryDirectory() as profile,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        child = subprocess.Popen(
            [
                shutil.which("google-chrome"),
                "--headless",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--user-data-dir=" + profile,
                "http://127.0.0.1:" + str(server.server_port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not done.wait(180):
                raise TimeoutError("Headless browser timed out")
        finally:
            child.terminate()
            try:
                child.wait(timeout=6)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            server.shutdown()
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def main():
    x, sr = sf.read(ROOT / "examples/reference-voices.wav", dtype="float32")
    assert sr == 16000
    det = Listener()
    cpu = []
    events = []
    for i in range(0, len(x) - 2559, 2560):
        start = time.perf_counter()
        r = det.feed(x[i : i + 2560])[0]
        cpu.append((time.perf_counter() - start) * 1000)
        events.extend(dict(seconds=r["seconds"], word=w) for w in r["events"])
    det.reset()
    fragmented = []
    for i in range(0, len(x), 379):
        fragmented.extend(
            dict(seconds=r["seconds"], word=w)
            for r in det.feed(x[i : i + 379])
            for w in r["events"]
        )
    assert events == fragmented
    new = play_browser(HERE, HERE / "wakewords.js", x)
    previous = play_browser(ROOT / "models", ROOT / "wakewords.js", x)
    alt = play_browser(HERE / "alternate", HERE / "wakewords.js", x)
    alt_cpu = Listener(HERE / "alternate")
    alt_events = [
        dict(seconds=r["seconds"], word=w) for r in alt_cpu.feed(x) for w in r["events"]
    ]
    assert alt["events"] == alt_events
    assert new["events"] == events, (events, new["events"])
    det.reset()
    silence = det.feed(np.zeros(32000 * 2, dtype="float32"))
    assert not any(h["events"] for h in silence)
    # Once history is entirely silent the graph and its input stay constant indefinitely.
    assert all(
        silence[-1]["scores"][w] < det.c["operating_points"][w]["threshold"]
        for w in det.c["words"]
    )
    scene, rate = sf.read(
        ROOT / "examples/commands-and-confusables.wav", dtype="float32"
    )
    assert rate == 16000
    det.reset()
    seq = [
        dict(seconds=h["seconds"], word=w) for h in det.feed(scene) for w in h["events"]
    ]
    result = dict(
        silent_window_scores=silence[-1]["scores"],
        immediate_followup_fixture_events=seq,
        cpu_p50_ms=float(np.median(cpu[1:])),
        cpu_p95_ms=float(np.percentile(cpu[1:], 95)),
        sample_count=len(x),
        chunk_parity=True,
        events=events,
        browser_v1=previous,
        browser_v2=new,
        browser_alternate=alt,
    )
    (HERE / "runtime.json").write_text(json.dumps(result, indent=2))
    print(
        "browser v1/v2 median, p95",
        [(r["p50_ms"], r["p95_ms"]) for r in [previous, new]],
        "events",
        events,
    )


if __name__ == "__main__":
    main()
