# GPT-6.3 head-camera localization

[Setup](../README.md#run-from-a-fresh-clone) · [Head-mode recording](../demo/head/sequence.mp4) · [Episode report](../demo/head/report.json)

## Current nine-task workflow

From the measured initial pose, select **Init tasks** once. With `--execute`, this requests localization, planning and automatic execution of the enabled tasks. In preview mode, the same button can request a read-only plan for task 1. The [shared controller](shared-pickup.md) uses fresh head images, measured joints, calibration and aligned depth to check the mug rim before pickup.

On an instrumented bench, [bench vision](../bench_vision.py) requests the landmarks needed by the selected tasks before the arms obscure them. Astra marks the filter ring and kettle switch as needed in one unmodified RGB image. The controller refines those pixels against local edges, projects them with the calibrated camera and measured table height, and checks that the robot stayed still. The resulting estimates are saved in `bench/estimate.json`.

See [workflow and device limits](workflow.md) before testing. The physical adapter currently supports task 1 only.

### Task 2 placement target

The camera shows three marks while placing the mug. The console draws them over the live image. The model input, saved head images and video remain free of overlays.

| Mark | Meaning |
| --- | --- |
| Orange diamond | Astra's original point on the upper filter rim, reprojected from the initial observation. |
| Cyan crosshair | Desired center of the seated mug rim. The dashed line follows the edge-refined filter axis to the small circle at the center of the stand. |
| Green dot | Last measured mug rim center. The dot appears only when the mug is upright on the stand and the edge fit succeeds. It disappears during motion. |

Perspective puts the top of the filter, the mug rim and the base at different pixels. Compare the green dot with the crosshair. Both use the same horizontal plane, one measured mug height above the support. The target assumes a coaxial stand with an 80 mm disk whose top is 5 mm above the table. A different stand requires a new geometric calibration.

Astra chooses **wrist** poses from the image, feedback and [numerical examples](../right_skills.py). The wrist stays offset from the center of the grasped mug. At decision boundaries the [controller](../sequence_control.py) sends the observed mug center minus the target in table axes, with positive X forward and positive Y left. The planner can request a correction before release. After withdrawal, the measured radial error must fit within the difference between the stand and mug radii, 5 mm for a 70 mm mug. An ambiguous or missing rim cannot confirm placement.

To inspect a trial, compare `bench/estimate.json` → `grounds` with `place_mug_under_filter/NN/observation.json` → `measured.placement` and the commands in the adjacent `reply.json`. `error_xy_mm` is the signed error and `error_mm` its length. The independent MuJoCo audit in `simulation-metrics.json` is available only after the session ends.

### Task 3 power button and original kettle base

Both simulators place the power button on the upper end of the handle. The controller requests `switch` while the kettle is seated and upright. The model must identify a distinct actuator and report `mount: handle_top`. A handle landmark alone, a base control or an unknown mount cannot authorize this fit. Make sure the button is visible even if part of the lid is outside the image.

The [nominal dimensions](../kettle_switch.py) come from the scaled handle model. The circular button has an 11 mm radius and its resting top face is 235 mm above the table. The [metric estimator](../head_vision.py) projects the proposed center onto that plane and fits the circle against RGB edges. The motion frame `switch` uses the fitted X and Y with its origin on the tabletop. Check `bench/reply.json` for the mount and visual evidence and `bench/estimate.json` for the original pixel, refined pixel, plane height, XY and edge support.

With the handle pointing 30° back from the robot's right, adding (+41.5, +71.9) mm in table axes to the seated button's XY gives the original `kettle_base` center. Moving the kettle also moves the button. The controller keeps the original base reference for return. The same measurement is needed for pickup when tasks 3 and 4 are skipped. A different kettle or starting orientation requires its own calibration.

The [offline MuJoCo test](../test_bench_vision.py) supplies a deliberately offset button pixel on a rendered head image. It checks that both the button and base estimates agree with the fixture within 1 mm per axis. This checks the geometry and edge fit. It does not establish live model recognition or physical accuracy.

## Five-stage archive

The earlier experiment below used a different camera and fixture. Its measurements and recordings describe that setup.

![GPT pixels on one simulated head-camera image. The labels were drawn after inference.](../demo/head/nominal.png)

## Inspect a photograph

The following command sends the selected image to Codex. It runs no motion controller. It preserves the image resolution after applying the EXIF orientation. The results are 2D locations only. Use `--only mug` to request a single landmark.

```bash
./prometheus locate --image ../UnifoLM-WLA-Prometheus/lerobot-ext/wla/objetos_cafe/mesa_cafe.jpg
```

This example assumes the team's WLA clone is next to this one. An absolute path to another RGB photograph also works. The output folder contains the unmarked input (`head.png`), the model request and response, `targets.png` with the original GPT points, and `measurements.json` with accepted and rejected targets. A photo with no accepted targets returns a nonzero exit status.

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

The [team's equipment notes](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/er1/conhecimento/mesa_do_cafe.md) locate the real power switch on top of the handle. The **archived MuJoCo benchmark** has a vertical plunger on the base. Its calibration accepts only a base-mounted actuator. In photos, the standalone landmark `handle_top` identifies the handle itself. It cannot supply a missing switch coordinate.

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

## How the archive checked metric estimates

[Head vision](../head_vision.py) uses the head-camera intrinsics and pose at capture time. It intersects a ray through each pixel with a horizontal plane at the expected feature height. The model sees the unmarked RGB image and the request. It receives no depth, object positions or overhead views. The [edge fit](../rim_fit.py) projects a circle of known radius into the image and searches near the GPT point for the best alignment with RGB edges. It rejects ambiguous matches, weak or clipped rims and corrections over 24 mm. There is no fallback to the color detector. The system samples before skills and does not continuously track a moving object. For placement, the estimated rim height includes the commanded 82 mm lift.

In two static simulated views ([nominal](../demo/head/nominal.json) and [displaced](../demo/head/shifted.json)), the ten points had a mean pixel error of 2.97 px. Mean planar error was 3.09 mm after projection and 0.21 mm after the edge fit. The [diagnostic](../inspect_head.py) reads simulated object centers only after saving estimates. In the [assisted run](../demo/head/observations.json), the model localized the utensils from four head images. The [simulator](../demo/head/report.json) measured 185.11 mm of lift, palm and three-finger contact on the handle, 66.88° peak tilt, 75.82 mL collected and zero modeled spillage. These measurements depend on the prepared scene.

The generic `Camera` class expects a rectified image registered to the robot frame. It accepts a 3 × 3 intrinsic matrix, the camera origin in meters and a rotation with world-frame columns for camera right, down and forward. A single pixel defines a ray. Metric positioning needs verified feature heights and sizes or a depth measurement such as calibrated stereo. Check errors against independent ground truth before considering any physical trials. The supplied `RIMS` values describe the simulator assets.
