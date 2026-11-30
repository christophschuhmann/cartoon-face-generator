# Metric depth, gaze and pointing in Camera Captions

Open [Camera Captions](/camera-captions/) on your running Robby instance. The **Local depth, gaze & hands** selector applies to both new photos and all twelve views in a room scan. Indoor is the default. Choose the outdoor checkpoint for road scenes, or **Off** for the original captioning workflow. The standalone page served at `/static/spatial-examples/index.html` contains actual rendered examples, their source credits and the full downloadable JPEGs.

## What runs where

A photo upload starts the local worker and the existing OpenRouter caption request concurrently. The persistent worker runs two branches concurrently. One branch predicts a metric depth image. The other finds faces, estimates gaze from both eyes and head pose, and finds hand joints. On return the server associates the results with Inkling's or Qwen's boxes. The client receives compact coordinates, distances, statuses and timings. Captured photos and dense depth maps are held in server memory during processing. The browser keeps photos and results in its existing local history.

| Component | Implementation | Output |
| --- | --- | --- |
| Depth | Depth Anything V2 Metric Small, 24.8M parameters. Separate indoor and outdoor checkpoints. FP16 on CUDA, FP32 on CPU. | One axial depth map per frame shared across every object |
| Faces | YuNet proposes faces, then MediaPipe Face Landmarker refines up to six cropped faces. A full-frame landmark pass handles missed proposals. | Eye regions and visible face extent |
| Gaze | Intel head-pose-estimation-adas-0001 and gaze-estimation-adas-0002, OpenVINO CPU | Eye origin, unit gaze vector, possible target, camera-facing direction or uncertainty |
| Hands | MediaPipe Hand Landmarker, CPU | 21 joints per detected hand, index extension and a projected pointing ray |
| Association | Local geometry | References to object indices in that frame, possible target, ambiguity or no visible match |

Metric models and their domain limits are documented in the [indoor card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) and [outdoor card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf). Additional model references include [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [Intel gaze estimation](https://docs.openvino.ai/2023.3/omz_models_model_gaze_estimation_adas_0002.html) and [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

## Interpreting a result

Depth input preserves aspect ratio, using a 518-pixel short edge and a 784-pixel long-edge cap, rounded to patch multiples. For each box, the median of its central 40% along both axes gives `depth_z_m`. The interquartile interval is in `depth_iqr_m`. The API converts axial depth to the radial `distance_m` used by Robby's voxel map, using the box center, image aspect and horizontal field of view. Single photos assume 65°. Sweeps use the lens setting selected before capture. When the central depths vary widely the UI labels the caption-based fallback. A depicted subject inherits its identified print or screen surface's range. The original caption estimate is preserved as `caption_distance_m`. The raw model reply also remains available. Provider box-unit mismatches can be corrected when independently localized eyes or hands support rescaling.

The amber skeleton shows hand-landmark predictions. A straight index with other fingers curled can generate a pointing ray. A foreshortened finger, unresolved overlap or missing target can leave the target unassigned. Cyan shows the gaze estimate. Tiny or occluded eyes are marked uncertain. Camera-facing gaze gets a marker; it does not receive an arbitrary object. For lateral gaze the algorithm compares the estimated 3D gaze direction with candidate object regions using their depths. Targets are hypotheses about the photo. Reflections, posters, transparent objects, camera optics, perspective and unrelated objects along the same ray can all produce errors.

## Which object fits a direction?

The captioner proposes up to eight boxes. Local geometry runs independently of the captions' claims about attention. The dotted rays and numbered boxes refer to the original frame. The method uses the following steps.

```text
for each extended index finger:
    start at the fingertip
    extend the direction from the index base and middle joint through the tip
    compare each eligible box with the forward ray in aspect-correct image coordinates
    keep fingertip overlaps at a compatible depth, ray crossings and misses within 9 degrees
    rank by angular miss plus a small projected-distance cost
for each usable pair of eyes:
    transform the gaze vector into camera coordinates
    form a 3D rectangle for each candidate at its estimated axial depth
    find the smallest angle to any point of that rectangle
    compare plausible targets with each other and with the direction of the lens
if two objects score similarly: report ambiguity
if no object is supported: report lens direction, direction only or no visible target
if hand and gaze independently pick one box and have a unique common owner: report agreement
```

The normalized image coordinates span 0–1000 on each axis. The forward test considers interior intersections and extrema along the rectangle edges. The hand rank adds 0.008 per projected unit to the angle in degrees and requires a 1.6-point lead. Gaze compares angular errors up to 16° and requires a 4° lead. In the 12° lens cone, a visible foreground object must be closer to the camera than 90% of the eye's depth and fit within 4°. In the surrounding cone up to 22°, an object must also beat the lens direction by 4°. With a foreshortened finger, the hand-relative 3D joint direction can support a lens estimate up to 12°, or “near the lens” up to 23°. Otherwise its target stays unresolved. When fingertip depth is missing, apparent overlap is reported as overlap in the photograph. A viewer cannot infer physical contact from that alone. These thresholds are geometric heuristics with no probability calibration or measured angular accuracy.

Each cue in the API carries an English `statement`. Object matches include a zero-based `target_index`; the visible statement uses one-based box numbers. A `candidates` array contains up to three geometrical hypotheses with the closest point, angular offset and method. A `ray_end` lets the overlay extend the direction to the frame edge. The optional `spatial.agreements` array records same-person, same-target corroboration. Old photos retain their original model output. New photos and scans default to English captions, with German available in the capture controls.

## Run the worker

The HTTP service runs the worker as a separate Python 3.12 process and loads its local weights on first use. Run the standard Robby setup and then prepare an isolated worker environment. From this directory, using a Python with venv and pip available:

```bash
python3.12 -m venv .spatial-venv
.spatial-venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.spatial-venv/bin/pip install transformers==5.15.0 'numpy==1.26.4' Pillow mediapipe==0.10.32 opencv-contrib-python==4.11.0.86 openvino==2025.4.0
python3.12 prepare_camera_spatial.py
export ROBBY_SPATIAL_PYTHON="$PWD/.spatial-venv/bin/python"
export ROBBY_SPATIAL_CUDA=1
python manage.py start
```

Run the last command with Robby's normal server interpreter. Use `ROBO_WEB_ONLY=1` when serving only web tools. Set `ROBBY_SPATIAL_DEVICE=cpu` to force CPU. If neither a dedicated interpreter nor the sibling `camera-spatial-env` is present, the server tries its own Python. The asset preparer checks SHA-256 digests and accepts `ROBBY_SPATIAL_ASSETS` to override the cache directory. It reuses the existing Face Landmarker asset. The cache for both depth domains and auxiliary models occupies about 205 MiB. The deployed host uses an isolated worker with access to its existing Torch installation.

A single worker processes one frame at a time. The caption server retains its existing concurrent-request limits. Before initializing CUDA, the worker checks for 2,200 MiB of free memory on its assigned physical card. It also checks available memory before each depth pass, caps the PyTorch allocator at 512 MiB and can move inference back to CPU. The CUDA driver context consumes additional memory. The other local networks use CPU. If the worker is unavailable, captions still work and the UI reports the failure.

## Reproduce the checks

- `python -m pytest -q test_camera_captions.py test_camera_spatial.py` covers decoding, meter conversion, image surfaces, independent box-scale checks, ambiguous hand targets and camera-facing gaze.
- With Playwright and Chrome, `python browser_camera_spatial.py --url https://YOUR-HOST --output /tmp/spatial-results photo1.jpg photo2.jpg` uploads real photos and saves the rendered overlays, full JPEGs and raw API results. Use photos you can send to the selected caption provider.
- `python browser_camera_circle.py panorama.jpg --panorama --live --url https://YOUR-HOST` exercises a twelve-view sweep, model inference, local storage and JSON export.
- `python benchmark_camera_depth.py SampleRedwoodRGBDImages.zip` compares axial depth against valid registered sensor pixels in the same central box regions. The ZIP is available from the [Open3D RGB-D example](https://www.open3d.org/docs/latest/tutorial/geometry/rgbd_image.html). Generated caption boxes may differ between runs.

On this RTX 3090, five warm test photos took about **62–94 ms** each in the local worker while another job trained on the GPUs. The caption provider and network took the full photo request into the seconds range. A cold worker also pays Python import and model initialization costs. The running CUDA worker used about **0.6 GiB** according to nvidia-smi. CPU-only measurements across these photo shapes with three Torch threads were roughly **0.64–1.14 seconds**. The UI reports depth, gaze, hands and total local time per photo.

Five nearby frames from a single Redwood indoor scene yielded 25 directly comparable box depths. Median absolute axial error was **0.48 m**, mean absolute error **0.51 m** and mean signed error **+0.51 m**. The 25 cm grid can therefore give finer coordinates than the image warrants. This is a smoke test on one scene. The pointing trials matched a globe, a map or its tabletop, left an empty backdrop unassigned and distinguished a thumbs-up. The gaze trials included camera-facing eyes, a page as a possible target and a small face with unresolved gaze. These examples do not establish population-level accuracy.
