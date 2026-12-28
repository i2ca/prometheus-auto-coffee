# Physical Prometheus · Stage 1

[Setup](../README.md#run-from-a-fresh-clone) · [Head-camera vision](head-vision.md) · [Bench template](bench.example.json) · [Source files](#adding-feedback)

The experimental adapter connects this workstation to the team's Jetson. It supports one right-handed pickup of an empty mug. Stages 2–5 remain simulation-only. The software has been exercised with emulated camera, joint, pressure and stop messages. **The physical grasp has not been tested.**

![Offline console with the recorded simulated scene and the detected mug center](console.png)

## Open the console

After the [normal installation](../README.md#run-from-a-fresh-clone), run these commands individually. Existing installations need the updated requirements for PyZMQ.

```bash
uv pip install -r requirements.txt
./prometheus head --dashboard-demo
```

Open the **full URL** printed after `Operator console` on this computer. It uses `127.0.0.1:8091` by default and includes a private session token after `#`. Use `--port 8092` to choose another local port. The demo replays the saved simulated head image and GPT response without connecting to the Jetson or calling the model. Click **Locate mug**. Use Ctrl+C in the terminal to end an idle session.

With the team's camera publisher running, switch to live observation.

```bash
./prometheus head --real --stages 1
```

- `./prometheus gpt --real --stages 1` and `./prometheus --real` open the same head-camera console. Without `--real`, `head` and `gpt` retain their simulation behavior. Add `--list-stages` to inspect a command without connecting.
- The default Jetson address is `192.168.123.164`. Override it with `--robot-host` and the actual IPv4 address. Use a trusted, dedicated robot network. The bridge's ZMQ protocol has no session authentication. Keep the local URL private and do not forward the web port.
- The default **Shadow** mode opens only receive sockets to the Jetson. It can show the camera even if the bridge is offline. It sends no robot commands. The operator can see camera age, bridge state, stop status, maximum reported upper-body motor temperature, current action and events.
- **Locate mug** sends one current RGB image through the authenticated Codex CLI to `gpt-6.3-astra`. Check that sending the view is appropriate. Opening the page alone sends no image to GPT. The model identifies the center of the top rim. The crosshair marks the last estimate and does not track a moving mug. The displayed confidence is the model's own score.
- Without calibration, measured geometry or fresh telemetry, detection ends in pixel coordinates. No automatic fallback uses a simulated position. A stale or invalid camera stream disables localization.
- Add `--video` to record the head feed to `runs/real-*/head.mp4`. Recording samples fresh frames at up to 10 Hz and omits gaps. Each run has an activity log and a folder per capture for the image, prompt, response and any successful estimate and trajectory. Keep these local. The repository ignores `runs/`.

## Required Jetson services

This adapter uses the team's [robot services](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/robo_g1) and [WLA conventions](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla). It does not start a service, change the robot's mode, set the starting pose or rearm the stop. No WLA inference server is required.

| Service | ZMQ ports | Data |
| --- | --- | --- |
| `cameras_wla_server.py` | SUB 5555 | `head_stereo_left`, timestamp and camera configuration. Use the inverted ZED in VGA, wide (`largo`) mode, 640 × 480 with padding. |
| `dex3_g1_server_v3_panico.py` | SUB 6001, 6002, 6004, 6007 | Body, right Dex3 and pressure pads, robot mode, latched panic and physical button status. |
| Same v3 bridge, only with `--execute` | PUSH 6000, 6003, 6006 | `rt/arm_sdk`, right Dex3 targets and a request to latch panic. No rearm command. |

Synchronize the PC and Jetson clocks. The camera rejects images over 500 ms old. The bridge checks the source time of the panic status and reception times of body, hand and mode updates. An old timestamp, wrong camera profile, missing pressure data, missing physical button or incompatible robot mode can block a trial. Resolve the cause before trying again.

## Measure and check a path without motion

1. Obtain the current **robot-specific** `~/servo_camera.json` from the team's calibration workflow, [grava_servo_camera.py](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/grava_servo_camera.py). It must match the mounted camera, output profile, eye swap, lens distortion and torso transform. The projector uses the waist angles from the G1. Recheck calibration after moving the camera.
2. Copy [bench.example.json](bench.example.json) to `~/coffee-bench.json` and replace all four nulls with measured numbers. The template cannot enable motion. Keep measurements and calibration outside version control.

| Field | Measurement |
| --- | --- |
| `table_z_m` | Signed tabletop height relative to the pelvis origin in meters with the robot in the test pose. Below the origin is negative. Accepted input range −0.100 to +0.020 m. Reach is checked separately. |
| `mug_height_m` | Height from tabletop to top rim, 0.085 to 0.095 m. |
| `mug_diameter_m` | Outside diameter of the straight cylindrical body and rim, 0.078 to 0.082 m. Exclude the handle. |
| `contact_kpa` | Positive contact threshold validated for this Dex3 with the team. Sum the positive changes in valid pressure channels per pad in kPa above the unloaded baseline. The maximum thumb pad and maximum opposing finger pad must each exceed the threshold. This signal does not measure payload or slip. |

3. Use the team's stationary, supported test setup with straight waist and both arms in the **Pose de gravação** configuration (`left_gravacao`, `right_gravacao`, `cintura_gravacao` from [pose_partida_dex1.json](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/pose_partida_dex1.json)). Keep the right hand open and unloaded. Use one empty, light, unbreakable mug with the handle pointing to the **robot's left**. Remove other objects, liquids and heat sources. The grip closes around the cylindrical body from the right.
4. Run the read-only check and click **Locate mug**. Independently measure the mug center in the pelvis frame and compare the displayed coordinates. X is forward and positive Y is left. Check the image, dimensions, table alignment, arm path, mechanical clearances and camera payload assumptions with the hardware team.

```bash
./prometheus head --real --stages 1 \
  --calibration ~/servo_camera.json --bench ~/coffee-bench.json
```

The projector intersects the calibrated ray with the measured rim plane and refines the center against the circular edge. The planner accepts X from 265 to 390 mm and Y from −255 to −115 mm for further checks. Many positions inside this rectangle still fail. On the **synthetic** bench at −65 mm, (330, −190) mm failed wrist reach while (270, −140) mm passed planning with a nominal recording pose. These are regression cases. Measure the actual bench and keep the true height even if the path is rejected.

## One supervised trial

**Check the physical stop and independent means of securing the robot first.** Follow the lab's G1 procedures and [Unitree's safety guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). A trained operator must be present with the physical stop within reach and everyone outside the swept area. Use exclusive control. Shut down any other teleoperation or policy command publisher. Validate the setup in shadow mode before enabling outputs.

The PC watchdog and web stop depend on the PC and the network. The v3 walking watchdog does not cover these arm commands. A disconnected network or crashed process can prevent a stop request from reaching the Jetson. A latched stop can also reduce grip and drop the mug. Do not rely on the browser as an emergency stop. This software has no independent collision sensing, balance control or slip detection.

```bash
./prometheus head --real --stages 1 \
  --calibration ~/servo_camera.json --bench ~/coffee-bench.json \
  --execute --video
```

1. The command enables the controls. The robot remains idle. The v3 bridge must already be in `loco` mode with the GPIO stop working and independently cleared by the operator. The controller holds the starting waist and left arm targets while moving the right arm and hand. It follows the team's unpowered left wrist pitch convention and assumes a 150 g camera on each wrist. Verify those assumptions. It sends no walking, leg or left-hand commands.
2. Click **Locate mug** again. Inspect the crosshair and position. After a successful check the one-use plan expires in 30 seconds. Check the operator box and continuously press **Hold to run pickup**. A click alone cannot start. The controller checks the pose and rim again before arming. A change over 4 mm in the rim estimate cancels the attempt.
3. The right hand approaches, establishes an unloaded pressure baseline, moves alongside the mug and closes. The adapter reuses [pick_cup](../skills.py) with a wrist target 57 mm above the measured table. It checks modeled self-contact and elbow, wrist and hand clearance before and during motion. The model cannot account for unmeasured objects or calibration errors. The planned arm and finger rates are capped at 0.19 and 0.75 rad/s. The plan must fit within 45 seconds.
4. A lift requires opposing contact over at least four distinct samples and 250 ms. With continued contact the controller requests a 55 mm lift, holds for one second and reverses the lift to lower the mug at the starting point. It then requests a latched v3 stop. It does not automatically open the hand or retract. **Finished** confirms a completed command sequence and bridge stop acknowledgment. Visually verify the actual mug position.
5. Releasing the pointer, losing focus, pressing **Stop** or Escape, losing the camera or telemetry, or losing contact after closing requests an abort. Browser heartbeats expire after 500 ms and an independent PC monitor checks command gaps against 100 ms. Use the physical stop for an emergency or any unconfirmed stop. Follow the team's recovery procedure. There is no automatic restart.

## Adding feedback

- [real.py](../real.py) owns the trial state. Add read-only values in `Station.snapshot()` or publish a measurement with `Station.update()`. Keep blocking work away from the control loop.
- [station.py](../station.py) serves `GET /api/state` at the browser's polling rate, about 4 Hz, and `GET /api/frame.jpg` at about 10 Hz. The browser uses the URL fragment for the session header. HTTP actions enqueue requests and never accept joint or torque targets.
- Edit [web/index.html](../web/index.html), [web/station.css](../web/station.css) and `updateReadings()` in [web/station.js](../web/station.js). No build step or external JavaScript library is required. Use the offline demo to inspect edits.
- [real_camera.py](../real_camera.py), [real_projection.py](../real_projection.py), [real_motion.py](../real_motion.py) and [real_bridge.py](../real_bridge.py) separate image acquisition, geometry, planning and transport. MuJoCo provides kinematics, geometric checks and gravity estimation. Live commands use measured state, with no simulator time stepping or access to simulated mug coordinates.
- Run `./prometheus test` for offline regression tests. The bridge tests use in-process mock sockets.
