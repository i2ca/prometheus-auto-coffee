# GPT-6.3 head-camera localization in the five-stage archive

[Setup](../README.md#run-from-a-fresh-clone) · [Head-mode recording](../demo/head/sequence.mp4) · [Episode report](../demo/head/report.json)

For current runs and checkpoints, see the [nine-task workflow](workflow.md). To reproduce the archived head-camera experiments, use `head` with `--through` or `--stages` and omit `--config`. The standalone `locate` command only inspects an image.

The head camera sees a perspective image of the workbench. The model identifies the requested landmarks in this image. For simulation, a calibrated camera and known utensil geometry turn these pixels into XY positions in meters. The motion controller follows the existing skills in a fixed order. The examples on this page run without robot hardware. See the [physical G1 guide](real-robot.md) for `--real_robot true`, live images, ZED distortion and measured waist transforms.

![GPT pixels on one simulated head-camera image. The labels were drawn after inference.](../demo/head/nominal.png)

## Try it

Run these from the repository root. Each command uses an authenticated Codex CLI account with access to `gpt-6.3-astra` and consumes model quota. New results go to individual folders in `runs/`.

```bash
# Inspect one simulated frame in a single model call.
./prometheus locate
./prometheus locate --cup .270 -.160 --filter-xy .390 -.028 --kettle .355 .178

# Use one visual estimate to pick up a repositioned mug.
./prometheus head --through 1 --cup .330 -.160

# Reproduce the recording with a simulated human switching on the kettle.
./prometheus head --video --stages 1,2,4,5

# Run all five robot stages in a shifted layout. Use --headless to skip the window.
./prometheus head --through 5 --video --cup .325 -.181 --filter-xy .337 -.018 --kettle .331 .152
```

With assisted heating, the controller skips the switch observation and makes four calls. With all five robot stages in `head` mode the five model calls locate the mug, the dripper and raised mug together, the switch, the kettle lid, and the dripper again. The three hand-relative actions use the existing wrist trajectory. Each required landmark must pass validation before its skill starts. The videos use external cameras for playback only. The archived `gpt --through 5` mode uses the overhead detector to mark targets and asks GPT to choose commands.

## Inspect a photograph

The following command sends the selected image to Codex. It runs no motion controller. It preserves the image resolution after applying the EXIF orientation. The results are 2D locations only. Use `--only mug` to request a single landmark.

```bash
./prometheus locate --image ../UnifoLM-WLA-Prometheus/lerobot-ext/wla/objetos_cafe/mesa_cafe.jpg
```

This example assumes the team's WLA clone is next to this one. An absolute path to another RGB photograph also works. The output folder contains the unmarked input (`head.png`), the model request and response, `targets.png` with the original GPT points, and `measurements.json` with accepted and rejected targets. Simulation also produces `evaluation.json`. A supplied photo with no accepted targets or an incomplete simulation check returns a nonzero exit status.

### Results with recorded images

On the team's [640 × 480 ZED left head image](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/objetos_cafe/mesa_cafe.jpg), four points fell inside the corresponding [annotated object boxes](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/objetos_cafe/objetos.json). The model declined to locate the switch. In a [second scene without coffee utensils](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/execucoes/real_ep0/obs_0000.npz), the model rejected all six requests. See the [saved responses](../demo/head/photo.json).

| Target | Pixel (u, v) in the coffee photograph |
| --- | --- |
| Mug rim | (351, 229) |
| Dripper ring | (359, 182) |
| Kettle lid | (445, 147) |
| Open coffee jar | (272, 253) |
| Kettle switch | No reliable observation |

### Two different kettles

The [team's equipment notes](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/er1/conhecimento/mesa_do_cafe.md) locate the real power switch on top of the handle. The MuJoCo scene has a vertical plunger on the base. The detector requests a distinct visible actuator and its mount. In photos, `handle_top` labels a separate reference point. An observation of the handle never supplies a missing switch coordinate. The metric estimator rejects a handle-mounted switch because its height, shape and motion differ from the simulated plunger.

In the coffee photograph, the model placed the top of the handle at (473, 163). In frames 0 and 240 of the [LCAD/UFES kettle-switch recording](https://huggingface.co/datasets/LCAD-UFES/prometheus-g1-dex3-kettle-switch-tactile/blob/351f735934bac761679ba05bd1644778c61be50f/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), it reported (463, 154) and (478, 159). We decoded these two left-head frames to RGB without cropping or scaling. In all three images the model declined to identify a distinct power switch. The video frames also contain two mugs. The model selected one despite the ambiguity.

These images give a limited check of recognition. The boxes provide no ground truth for the exact rim centers, depth or grasp accuracy. The real and simulated kettle handles also face different directions. The [wrap grasp](skills.md#kettle-handle-grasp) assumes that the handle faces +Y. The simulator checks the palm and finger contacts before lifting. A lid center alone does not establish the orientation or clearance of the real handle.

## Reuse in Python

```python
import numpy as np
from PIL import Image
from vision import locate_gpt

frame = np.array(Image.open("demo/head/nominal-input.png").convert("RGB"))
uv, confidence = locate_gpt(frame, "mug")  # Sends one RGB image.
print(uv, confidence)
```

Use RGB uint8 arrays in height × width × 3 order. Convert BGR from OpenCV to RGB first. The result uses the original image pixels, with the origin at the top left. The confidence is self-reported and uncalibrated. `locate_gpt` raises `ValueError` for uncertain, missing or invalid points. The overhead `vision.coordinates()` conversion is specific to the orthographic camera and cannot be used for these pixels.

To query several landmarks with one call, use `reply = head_vision.request(frame, ["mug", "grounds"], output_directory)` and then `locate_gpt(frame, "mug", reply=reply)`. Supported identifiers are `mug`, `grounds` (filter ring), `switch`, `lid` (kettle), `jar` and `handle_top` (image only).

## How metric estimates are checked

[Head vision](../head_vision.py) uses the head-camera intrinsics and pose at capture time. It intersects a ray through each pixel with a horizontal plane at the expected feature height. The model sees the unmarked RGB image and the request. It receives no depth, object positions or overhead views. The [edge fit](../rim_fit.py) projects a circle of known radius into the image and searches near the GPT point for the best alignment with RGB edges. It rejects ambiguous matches, weak or clipped rims and corrections over 24 mm. There is no fallback to the color detector. The system samples before skills and does not continuously track a moving object. For placement, the estimated rim height includes the commanded 82 mm lift.

In two static simulated views ([nominal](../demo/head/nominal.json) and [displaced](../demo/head/shifted.json)), the ten points had a mean pixel error of 2.97 px. Mean planar error was 3.09 mm after projection and 0.21 mm after the edge fit. The [diagnostic](../inspect_head.py) reads simulated object centers only after saving estimates. In the [assisted run](../demo/head/observations.json), the model localized the utensils from four head images. The [simulator](../demo/head/report.json) measured 185.11 mm of lift, palm and three-finger contact on the handle, 66.88° peak tilt, 75.82 mL collected and zero modeled spillage. These measurements depend on the prepared scene.

The generic `Camera` class expects a rectified image registered to the robot frame. It accepts a 3 × 3 intrinsic matrix, the camera origin in meters and a rotation with world-frame columns for camera right, down and forward. A single pixel defines a ray. Metric positioning needs verified feature heights and sizes or a depth measurement such as calibrated stereo. Check errors against independent ground truth before considering any physical trials. The supplied `RIMS` values describe the simulator assets.
