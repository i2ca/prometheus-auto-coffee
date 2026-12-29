# Physical Prometheus · Pickup and task observation

**Physical I/O is opt-in.** The default device is MuJoCo. Use `--real_robot true` on the command line for the whole physical run. The `pickup` station retains the legacy `--real` alias. YAML alone cannot authorize physical I/O. Check the resolved settings with `--show-config` before using any new profile. In particular, a profile can enable execution or pose controls.

With the shipped defaults, `./prometheus pickup --real_robot true` opens read-only Shadow. See [Initial pose on Prometheus](#initial-pose-on-prometheus) before enabling presets. Both presets command both arms, hands and the waist. Use `--enable-poses` for presets and planning, or `--execute` for presets and [one supervised pickup](#one-supervised-trial). Pose preparation takes priority over the workflow. Close the idle preparation console and restart without `--enable-poses` to use the task sequence. See [the shared pickup guide](shared-pickup.md) for the simulation workflow.

[Setup](../README.md#run-from-a-fresh-clone) · [Head-camera vision](head-vision.md) · [Primitive protocol](primitives.md) · [Bench template](bench.example.json) · [Source files](#adding-feedback)

The experimental adapter connects this workstation to the team's Jetson. Only task 1 has a physical motion controller, for a right-handed pickup of an empty mug. **The integrated physical pickup has not been tested end to end.** The operator's grip calibration covers the measured empty mug. Tasks 2–9 support [read-only observation](#observe-task-boundaries) of externally completed actions.

The [six-command trial](../demo/primitives/pickup.json) measured **48.766 mm of final mug lift in MuJoCo**. The [archived head video](../demo/pickup/head.mp4) shows an earlier simulation that used a different policy format. Neither record authorizes a physical trial. Never replay simulated targets on the robot.

![Offline console with the recorded simulated scene and the detected mug center](console.png)

## Configure pickup limits

Edit `limits` in [config.yaml](../config.yaml) or the YAML file selected by `--config`. The station reads it at launch. A separate profile can specify just one field. Omitted fields use the original built-in defaults, independently of local edits to `config.yaml`. A vector replaces the entire corresponding vector. Each YAML comment describes the check and its units.

| To investigate | Groups under `limits` |
| --- | --- |
| Starting pose, arm and finger motion, base tilt, drift after capture | `posture`, `capture` |
| Reachable mug area, bench height, table clearance and supported mug sizes | `workspace`, `mug` |
| Landmark confidence, rim fit, depth coverage and tabletop estimates | `vision`, `depth`, `table_fit` |
| Planned speeds, IK error, in-motion tracking, contact and motor targets | `motion`, `contact`, `motor` |
| Camera and joint freshness, bridge watchdog, tracking and temperatures | `telemetry`, `bridge`, `thermal` |
| Repeated measurements, confirmation expiry, heartbeat and browser freshness | `station`, `console` |

For example, this partial profile restates two shipped values.

```yaml
limits:
  posture:
    base_tilt_rad: 0.075
  station:
    rgb_depth_delta_mm: 15.0
```

Review the effective values without starting a camera or connecting to the robot.

```bash
./prometheus pickup --real_robot true --show-config
./prometheus pickup --config config/pickup-sim.yaml --real_robot true --show-config
```

The numerical examples below describe the shipped profile. The two pickup adapters share the controller settings. Physical I/O still requires explicit selection, measured profiles and the existing operator confirmations. The physical contact threshold in `limits.contact.validated_kpa` must match both `config/local/bench.json` and the approved right-hand record in `config/local/dex3-contact.json`. Editing YAML alone cannot validate a measurement. The simulated bench retains its own synthetic contact threshold.

## Open the console

The default `./prometheus` and its `coffee` alias open the [nine-task workflow](workflow.md). Use the separate `pickup` station for supervised RGB-D calibration and trial controls. The offline dashboard below demonstrates the camera and earlier five-stage simulation controls.

After the [normal installation](../README.md#run-from-a-fresh-clone), run these commands individually. Existing installations need the updated requirements for PyZMQ.

```bash
uv pip install -r requirements.txt
./prometheus head --dashboard-demo
```

Open the **full URL** printed after `Operator console` on this computer. The demo uses `127.0.0.1:8091` by default. The pickup station chooses an available port. Both URLs include a private session token after `#`. Use `--port 8092` to choose another local port. The demo replays the saved simulated head image and GPT response without connecting to the Jetson or calling the model. Click **Locate mug**. Use Ctrl+C in the terminal to end an idle session.

Under **Coffee tasks**, choose a numbered task to play its recorded simulation. In Demo and Shadow, **Simulate** runs the local policy from stage 1 through the selected task in a new `simulation-*` folder inside the console run. The result shows mug lift, centering error, switch travel, kettle lift or volume received. The video stays on the saved example. The simulation uses its own scene and does not create a physical plan or use the live camera. Physical sessions offer replay only. **Go to mug controls** focuses the stage 1 controls without starting localization.

With the team's camera publisher running, switch to live observation.

```bash
./prometheus pickup --real_robot true
```

- Use `./prometheus --real_robot true --list-stages` to inspect all selected tasks and their capabilities without connecting.
- Use `./prometheus pickup --real_robot true --list-primitives` to inspect the supervised command profile offline. The station requires `pose`, `hand`, `shift` and `hold`. A configured allowlist must include all four. The [six-command pickup profile](shared-pickup.md#the-six-command-pickup-profile) narrows the general ranges printed by the command.
- The default Jetson address is `192.168.123.164`. Override it with `--robot-host` and the actual IPv4 address. Use a trusted, dedicated robot network. The bridge's ZMQ protocol has no session authentication. Keep the local URL private and do not forward the web port.
- The default **Shadow** mode subscribes to ZMQ and reads motor temperatures via HTTP GET. It can show the camera even if the bridge is offline. It sends no robot commands. The operator can see camera age, bridge state, stop status, upper-body motor temperatures, current action and events.
- **Locate mug** sends one current RGB image through the authenticated Codex CLI to `gpt-6.3-astra`. Check that sending the view is appropriate. Opening the page alone sends no image to GPT. The model identifies the center of the top rim. The crosshair marks the last estimate and does not track a moving mug. The displayed confidence is the model's own score.
- The separate **Inspect scene** control in the older Shadow dashboard sends one frame to the same model and marks visible objects. This inventory has no role in pickup planning.
- Without calibration, measured geometry or fresh telemetry, detection ends in pixel coordinates. No automatic fallback uses a simulated position. A stale or invalid camera stream disables localization.
- Add `--video` to record the head feed to `runs/real-*/head.mp4`. Recording samples fresh frames at up to 10 Hz and omits gaps. Each run has an activity log and a folder per capture for the image, prompt, response and any successful estimate and trajectory. Keep these local. The repository ignores `runs/`.

## Observe task boundaries

[task_machine.py](../task_machine.py) runs enabled tasks in order. The shipped settings open a read-only workflow with `./prometheus --real_robot true`. A run starting at tasks 2–9 always uses observation, even with `--execute`. [task_hardware.py](../task_hardware.py) checks fresh measurements through a read-only bridge. The operator must verify the objects as well as the posture. The physical kettle switch is in a different location from the simulated switch.

For a **separately authorized** multi-task trial beginning with task 1, `./prometheus --real_robot true --execute` first opens the [supervised pickup station](#one-supervised-trial). Follow the same preparation, independent checks and local confirmation as for a standalone trial. Selecting execution alone sends no motion command.

After a successful lift command and confirmed stop, the station tries to save a stationary measurement in the run's `checkpoints/01-pick_up_mug.json`. If it cannot obtain that measurement, the sequence stops. Otherwise the pickup station closes and a fresh read-only console opens for the remaining tasks. Use the new private URL. For task 2, the launcher supplies the measured task 1 file as the resume reference. **Control of the hand has ended.** A saved pose alone cannot establish that the mug is still held. It cannot restore the robot's state or authorize motion.

For authorized observation beginning at task 2, replace `real-...` with the actual run directory in the first example. Use the second command when the operator can independently verify the starting condition without a file. Run only one of these commands.

```bash
./prometheus --real_robot true --resume runs/real-.../checkpoints/01-pick_up_mug.json
./prometheus --real_robot true --start-at 2
```

1. Select the desired tasks in the [workflow profile](workflow.md). A resume file must match the physical station and the immediately preceding task. MuJoCo checkpoints cannot be loaded on Prometheus. With `--start-at`, the selected task number or name sets the first eligible task. Earlier actions are never replayed.
2. Verify and explicitly confirm the entry condition. Task 2 needs the upright empty mug already raised in the right hand. If a task is disabled, the operator must check that its required result exists before continuing past the gap.
3. Confirm the external result separately, only after independently observing it. Each check requires two fresh D435i RGB-D observations and corresponding measurements of the stationary body and right hand. The adapter compares the current posture to the preceding reference when available. Missing or stale feedback, movement or an incompatible reference blocks progress.
4. The console records a verified external observation as **observed** and writes its checkpoint. This status describes the operator's observation. It does not establish autonomous performance. Leave further tasks unconfirmed when their outcomes cannot be verified.

## Required Jetson services

The DGX subscribes to the team's [robot services](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1) using [WLA conventions](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/wla). Shadow needs no SSH session or WLA inference server. It does not start services, change modes, set a pose or rearm the stop.

| Service | Connection | Data |
| --- | --- | --- |
| `cameras_wla_server.py` | SUB 5555 | `head_stereo_left`, timestamp and camera profile. Both the original head D435i and inverted VGA ZED use the same key in `largo` mode, 640 × 480 with padding. |
| `dex3_g1_server_v3_panico.py` | SUB 6001, 6002, 6004, 6007 | Body, right Dex3 and pressure pads, robot mode, latched panic and physical button status. |
| `painel_diagnostico.py` | HTTP GET 8095 `/estado.json` | Separate motor casing and winding temperatures. Required for physical actions. |
| Jetson panel, physical pose sessions | HTTP 8095 | GET `/cintura.json` for status and POST `/pose_inicial` for one confirmed pose. |
| Same v3 bridge, physical sessions | PUSH 6006 | Request to latch panic. The console never sends a rearm command. |
| Same v3 bridge, supervised pickup only | PUSH 6000, 6003 | Shared `rt/arm_sdk` targets and right Dex3 commands. No left hand or locomotion commands. |

Synchronize the PC and Jetson clocks. The camera rejects images over 500 ms old. The bridge checks the source time of the panic status and reception times of body, hand and mode updates. An old timestamp, wrong camera profile, missing pressure data, missing physical button or incompatible robot mode can block a trial. Resolve the cause before trying again.

### If the console is waiting for the head camera

Check the route on the DGX. For an authorized Jetson inspection, use SSH with the actual address and check the listeners there.

```bash
ip route get 192.168.123.164
ssh unitree@192.168.123.164
# In the Jetson shell
cd ~/Script_Prometheus_int
ss -ltn '( sport = :5555 or sport = :6001 or sport = :6002 or sport = :6004 or sport = :6007 )'
```

**Full Jetson startup affects robot control.** The installed `init_prometheus-vla.sh` matched [revision e21897a](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1/init_prometheus-vla.sh). It activates `g1`, starts the cameras, v3 bridge, diagnostics, LiDAR and SLAM. The [bridge](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1/dex3_g1_server_v3_panico.py#L1102-L1120) starts latched but can switch the G1 into Loco mode and publish motor commands. Ctrl+C in the launcher stops its services. Leave startup, shutdown and rearming to the trained local operator. A latched stop can stay latched during observation.

**Camera only.** If the publisher is running, inspect its log and timestamps. If port 5555 is free and only the camera is needed, the Jetson operator can run the publisher independently. Use the command matching the installed sensor.

```bash
source ~/miniconda3/bin/activate
conda activate g1
# Original head D435i
python cameras_wla_server.py --sem-punhos --cabeca-realsense-como-zed \
  --cabeca-realsense-enquadramento largo
```

For an inverted ZED in the same Jetson environment, use this alternative.

```bash
python cameras_wla_server.py --sem-punhos --sem-cabeca-realsense \
  --zed-modo vga --zed-invertida --zed-enquadramento largo
```

Shadow reconnects automatically. Check the actual profile in the stream. The verified launcher sets `cabeca_realsense_como_zed` to true and selects `largo` for the D435i. The ZED calibration is invalid for this feed. Without bridge telemetry, the console can inspect images and locate pixels, but the stop state is unknown and path checks are unavailable.

## Private station files

Run `./prometheus configure` on the DGX to create a missing bench template offline. Git ignores `config/local/`. Keep calibration, measurements, images, `runs/` and console tokens private.

| File under `config/local/` | Purpose |
| --- | --- |
| `bench.json` | Measured table height, mug dimensions and contact threshold. A missing or unfinished template allows pixel observations only in Shadow. |
| `bench-measurements.json` | Manual notes for the tabletop, pelvis reference and mug dimensions. |
| `dex3-contact.json` | Right-hand calibration record and operator confirmation of the lift threshold for this empty mug. |
| `head-d435i.json` | Color intrinsics and measured D435i mount for the supervised trial. A nominal URDF mount permits previews only. |
| `head-zed.json` | ZED calibration imported with `./prometheus configure --zed ~/servo_camera.json`. |

### D435i head mount in Shadow

Use the existing private `config/local/head-d435i.json` if the mount has already been calibrated. The operator-supplied profile uses `mount_source=operator_calibration`. The previous model-based profile is saved locally as `config/local/head-d435i.urdf-backup.json`. The console checks live intrinsics and compares serial numbers if the publisher supplies one. Otherwise the operator must confirm the physical camera identity.

The active transform satisfies `p_camera = R_camera_tronco @ p_torso + t_camera_tronco`. Given the optical axes as columns of `R_torso_camera` and optical center `center_torso_m`, orthonormalize the rounded rotation using its nearest proper rotation, transpose it, then compute `t_camera_tronco = -R_camera_tronco @ center_torso_m`. Apply the measured waist transform only at capture time. The stored source matrix, quaternion and zero-waist pelvis center are reference data. The active transform uses the two fields ending in `_tronco`.

After restarting Shadow, use **Locate mug** on a stationary mug. Compare the estimated rim center with independent measurements at several locations. Record signed differences in millimeters. The reported Z uses the bench and mug heights, so verify these separately. A pixel-only result cannot validate the transform. Keep physical pickup disabled during this check.

For the original head D435i, `largo` is a Jetson publisher setting. The publisher reports the 640 × 360 color intrinsics from the camera and pads the image to 640 × 480. Shadow accepts the inverse Brown–Conrady profile with five zero distortion coefficients. Recheck the live profile after a camera or firmware change.

Read the intrinsics once from a fresh stream. Skip the first command if the saved profile already matches. The second command **replaces the mount** in that file offline. Keep an existing measured transform if available.

```bash
./prometheus configure --real_robot true --read-d435i
./prometheus configure --d435i-urdf config/g1-d435i-mount.urdf --replace
```

The [bundled mount](../config/g1-d435i-mount.urdf) contains the original [d435_joint](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/assets/g1/g1_body29_hand14.urdf#L593-L599). Its fixed `origin` specifies `xyz` in meters (forward, left, up) and `rpy` in radians (roll, pitch, yaw) relative to `torso_link`. To adjust it for one station, edit those attributes in a copy under `config/local/` and rerun the second command with that path. The importer converts the link axes to optical axes following [rota_bracos.camera](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1/rota_bracos.py#L92-L97). The console reads the resulting JSON. This profile excludes the panoramic and wrist cameras.

Treat the resulting XY as a model estimate. The console flags nominal estimates for independent measurement. Verify the physical RGB center and mount, including any optical offset, before relying on the coordinates. The team's [older LiDAR fit](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/wla/mapa_ocupacao.py#L62-L68) gives a camera center about 74 mm farther left when composed with the nominal LiDAR mount and no torso or live orientation corrections. This comparison cannot establish the current error or a correction to apply to the mug.

Shadow requires matching live intrinsics, fresh joint telemetry and a complete bench file for path checks. The supervised pickup requires the measured D435i profile and updated, aligned raw depth.

## Measure and check a path without motion

For read-only task 1 planning, run `./prometheus pickup --real_robot true`. The pose detector compares all seven measured right arm angles with the initial and rest presets. The station always uses measured angles for planning. **Locate mug** takes a single image. **Plan pickup with GPT-6.3** requires the measured initial pose and an open right hand. It requests a fresh localization and a separate decision using the same frame, measured state and pickup limits. Confirm permission to share these observations before requesting model processing.

Astra can stop, request up to two fresh observations before motion, or propose six numeric commands in one batch. Three right wrist `pose` commands open the hand above the mug, lower it beside the wall and seat the fingers. A `hand` command closes the Dex3. A conditional `shift` requests 55 mm of wrist travel along the tabletop normal. A `hold` maintains the raised grasp for one second. The planner uses the measured mug base and table orientation to interpret the coordinates.

The three approaches each accept an independent request from 0.90 to 1.08 seconds. The controller applies a factor of 1.00 to 1.20 to the speed-limited duration of each approach. The geometry and finger angles are fixed for the measured profile. Closure and lift each request 0.90 seconds, subject to local speed limits. The model cannot change contact thresholds, add commands or move a different limb. A malformed or out-of-profile command anywhere in the batch blocks the whole plan.

In Shadow the D435i wall fit is diagnostic. The supervised trial requires both a valid rim fit and an independent wall fit with updated raw depth. A new RGB timestamp alone cannot prove depth freshness. A changed pose or a rim shift over 4 mm stops planning. For an accepted preview, compare `policy-request.json`, `policy-reply.json` and `plan.json` in the same `runs/real-*/capture-NN/`. The plan records the accepted `primitives` and retimed joint trajectories. A saved preview cannot start a trial.

Use `./prometheus pickup-check --real_robot true` to force read-only Shadow on an available local port. With the measured D435i mount the browser outlines the right-hand test area in yellow at the height of the mug rim. Check the center of the opening against this outline. The guide uses the measured waist angles and bench profile. It cannot establish clearance, grasp quality or physical readiness.

1. For a D435i, use the Shadow profile above. For a ZED, obtain the current **robot-specific** `~/servo_camera.json` from the team's calibration workflow, [grava_servo_camera.py](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/grava_servo_camera.py). It must match the mounted camera, output profile, eye swap, lens distortion and torso transform. The projector uses the waist angles from the G1. Recheck calibration after moving the camera.
2. Fill in `config/local/bench.json` (created by `./prometheus configure`) or use a private copy of [bench.example.json](bench.example.json) with `--bench`. The three geometry measurements support a rim estimate in Shadow. Leave `contact_kpa` null until validated. A measured candidate in `shadow_contact_kpa` enables the path preview. Keep measurements and calibration outside version control.

| Field | Measurement |
| --- | --- |
| `table_z_m` | Signed tabletop height relative to the pelvis origin in meters with the robot in the test pose. Below the origin is negative. Shadow accepts −0.100 to +0.060 m. The measured trial uses +0.058 m. Reach is checked separately. |
| `mug_height_m` | Height from tabletop to top rim. Shadow accepts 0.083 to 0.095 m. The measured trial uses 0.083 m. |
| `mug_diameter_m` | Outside diameter of the straight cylindrical body and rim, excluding the handle. Shadow accepts 0.070 to 0.082 m. The measured trial uses 0.070 m. |
| `contact_kpa` | Positive contact threshold validated for this Dex3 with the team. Sum the positive changes in valid pressure channels per pad in kPa above the unloaded baseline. The maximum thumb pad and maximum opposing finger pad must each exceed the threshold. This signal does not measure payload or slip. |
| `shadow_contact_kpa` | Optional positive candidate from the guided right-hand measurements. Requires Shadow and null `contact_kpa`. The path preview does not simulate grip pressure. |

The corrected Prometheus tabletop height is +58 mm relative to the pelvis origin. Set `table_z_m` to `0.058` directly. The rim of the 83 mm mug is at +141 mm. The previous floor-based estimate of −16 mm has been superseded. Apply a shell offset only when converting a new measurement taken from an independently verified shell reference. Restart the idle console after changing the bench file.

3. Inspect **Robot feedback → Starting pose**. **Unavailable** means fresh telemetry is missing. **Check pose** lists posture issues. Even if the station recognizes a rest posture, the six-command plan requires the measured initial pose and an open, unloaded right hand. The planner checks joint limits and geometry. The measured left arm stays fixed in the model. The left fingers are unmeasured and modeled at zero. Do not request a recording pose. Use an empty, light, unbreakable mug with the handle pointing to the robot's left.
4. Run the read-only check and click **Locate mug**. Independently measure the mug center in the pelvis frame and compare the displayed coordinates. X is forward and positive Y is left. Check the image, dimensions, table alignment, arm path, mechanical clearances and camera payload assumptions with the hardware team.

```bash
# Shadow with config/local/bench.json and the profile for the detected sensor
./prometheus pickup --real_robot true

# Alternative for a ZED with explicit file paths
./prometheus pickup --real_robot true \
  --calibration ~/servo_camera.json --bench ~/coffee-bench.json
```

The projector intersects the calibrated ray with the measured rim plane and refines the center against the circular edge. The planner accepts X from 265 to 390 mm and Y from −255 to −115 mm for further checks. Many positions inside this rectangle still fail. On the **synthetic** bench at −65 mm, (330, −190) mm failed wrist reach while (270, −140) mm passed planning with a nominal recording pose. These are regression cases. Measure the actual bench and keep the true height even if the path is rejected.

The Prometheus D435i workflow requires 30% visible rim support, a fit score of 0.20 and a score gap of 0.04. The gap compares the best fit with the strongest alternative center more than 5 mm away. These thresholds alone do not establish metric accuracy. See [rim_fit.py](../rim_fit.py). Projection, reach, clearance and repeatability checks still apply. A Shadow trajectory cannot be executed.

The 70 mm diameter, 83 mm high mug shifts the wrist approach 5 mm toward the center relative to the 80 mm cylinder. The nominal hand closure and lift in the preview cannot prove that the smaller mug will be held. The camera model assumes the rim is horizontal and the body has the same diameter as the rim.

The starting posture check allows absolute IMU roll and pitch up to 0.075 rad per axis. The waist joint limit for this check remains 0.055 rad. In the pickup console, `observation.json` records the action, bench geometry, available waist angles, IMU angles, base tilt limit, right arm pose, starting checks and stop latch for each capture.

For a D435i wall fit, `depth-check.json` records the result or the reason it failed. When both fits succeed, the console shows the XY distance between the depth and RGB centers and the file records `delta_mm` and `limit_mm`. A difference above 15 mm within a capture stops planning. The independent check for a rim shift between captures retains its 4 mm limit.

**Nearby surface Z** is the median height of depth samples 80–130 pixels from the detected center when enough samples are available. The file also records the interquartile range. Nearby objects can affect this diagnostic. It never changes the configured tabletop height or authorizes motion. These files stay in the local run folder.

## Right Dex3 contact measurements

With the v3 publisher already running, the hand open, stationary and unloaded, run `./prometheus dex3 --real_robot true`. The tool only subscribes to port 6002. It cannot position the hand or stop other controllers. The first 550 ms establish a per-channel median. The next ten seconds measure unloaded noise. The output includes channel counts and peaks for the thumb and opposing fingers. Raw samples and a report stay in `runs/dex3-*/`. Unloaded noise alone cannot establish a grasp threshold.

For an independently supervised bench procedure with an approved fixture, use `./prometheus dex3 --real_robot true --guided`. A trained operator must control the setup, keep the physical stop accessible and keep people clear of the hand. Use a supported, empty, unbreakable mug and no lift. Do not use a person's fingers to load the pads. Abort if independent confirmation of stable thumb and opposing finger contact is unavailable.

Each of three pairs starts with an unloaded measurement, followed by three seconds of established contact. For the first two pairs, the tool finds the highest unloaded peak on either side and the lowest simultaneous signal on both sides during contact. It reports the midpoint only if these ranges separate and the third pair independently brackets that value. This is an empirical candidate. Check it under the team's procedure against drift, empty closure, single-sided contact and representative supported grasps. The software never writes `contact_kpa` to the bench file. Contact does not prove grip stability or detect slip.

## Motor temperatures

The v3 bridge publishes a single average per motor. The DGX also reads the two temperatures of each joint from 12 to 28 from the diagnostic panel. **Robot feedback** shows the highest value for each channel. The peaks may come from different motors.

The console shows an amber casing warning from **60 °C**. The application blocks new physical requests at **75 °C casing** or **90 °C winding**. These are the application defaults in `limits.thermal` in [config.yaml](../config.yaml). The [Unitree G1 SDK](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/common/terminations.hpp) checks casing on channel 0 and winding on channel 1, with default overheat thresholds of 85 °C and 120 °C respectively. Those thresholds do not establish a safe operating temperature.

The station blocks motion when readings are missing, invalid, at least one second old, or inconsistent with the ZMQ averages. It permits at most 1 °C difference between averages and accounts for additional heat near either cutoff. The pickup watchdog checks the interlock while armed. The initial pose routine runs on the Jetson, so the DGX can only check before dispatch. Keep the physical stop within reach.

## Initial pose on Prometheus

The operator must be beside the supported robot with the physical stop in reach, both hands empty, exclusive control and the entire workspace clear. Check for stable live video and fresh telemetry. Leave the controls alone if the feed freezes. The [Unitree safety guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety) applies.

The operator confirmed that left wrist pitch (joint 20) remains passive by design. Verify that the deployed Jetson panel matches this setup before using either preset. The DGX cannot verify the deployed gains.

With the team's services already running, start the console on the DGX. Opening the page sends no pose request.

```bash
cd ~/humanoid/prometheus-auto-coffee
./prometheus pickup --real_robot true --enable-poses
```

Check **Real poses · Pickup planning only**. The console compares all seven right arm angles with the rest and initial presets. It offers the transition from rest to initial, or from initial to rest. It checks the measured start again before dispatch. Once the initial pose and open right hand are measured, **Plan pickup with GPT-6.3** can check a path without sending motor commands. Each pose request clears the previous plan. Use `--port 8092` to choose another local port.

Only the local operator may check the confirmation box and press **Move to initial pose**. This uses the [Jetson routine](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1/painel_diagnostico.py#L888-L892) once, via `POST /pose_inicial?tipo=inicial` on port 8095. It closes both hands, moves the waist and arms, then opens the hands and requests the bridge latch. The console checks the v3 interlock, upper-body speed and a fresh D435i image with raw depth before submitting. The Jetson independently selects the route and can fall back to a path without depth verification if its own depth feed drops. Keep the entire path clear.

**Return to rest pose** requests the Jetson's `descanso` preset. It lowers the arms and leaves both hands closed. It does not replay a previously measured posture. Each request requires fresh confirmation and a clear stop circuit.

**Closing the page or stopping the DGX process does not stop a dispatched Jetson routine.** **Stop robot** or Escape requests the v3 latch. Use the physical stop in an emergency. The console never rearms the bridge or retries a pose request. It monitors `/cintura.json` and the v3 stop latch. Verify the final pose visually, especially after a timeout or ambiguous response. The pose session cannot start pickup.

## One supervised trial

**A trained operator must be beside the secured robot with the physical emergency stop in reach.** Follow the lab's G1 procedures and [Unitree's safety guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). Keep everyone outside the swept area. Ensure exclusive control and shut down other teleoperation or policy command publishers. The web stop depends on the network. A latched stop can reduce grip and drop the mug. This adapter has no independent collision, balance or slip detection.

Use only the empty, unbreakable **70 mm diameter, 83 mm high mug** with its handle to the robot's left and, for fixed-profile execution, the tabletop **58 mm above the pelvis origin**. The operator confirmed **1.922 kPa** for both right thumb and opposing finger contact, including a lift of this mug. Check `config/local/bench.json`, `config/local/dex3-contact.json` and the calibrated `config/local/head-d435i.json`. Verify the measured coordinates independently and review the approach in Shadow.

Close any other idle pose console. Open the combined console on the DGX.

```bash
cd ~/humanoid/prometheus-auto-coffee
./prometheus pickup --real_robot true --execute
```

1. Opening the page sends no motion command. From rest, confirm the preset and select **Move to initial pose**. From initial, **Return to rest pose** is available with empty hands before the trial. Each preset clears the previous observation and plan. The Jetson latches the bridge after a preset. Follow the local recovery procedure before continuing in the same window. The DGX never rearms it. Check live video, Loco mode, the stop circuit, motor temperatures, the measured initial pose and the open right hand. **Plan pickup with GPT-6.3** captures a fresh observation. Neither a saved plan nor **Locate mug** alone can enable execution.
2. Review the target and the [six proposed commands](shared-pickup.md#the-six-command-pickup-profile). The trial requires repeated RGB rim and D435i wall estimates with updated depth. The XY centers must agree within 15 mm and RGB estimates must remain within 4 mm across captures. Stop if the displayed result disagrees with the real setup. The station checks the proposed batch against the computed plan at confirmation and again before motion.
3. Confirm the workspace and hardware stop locally, then click **Start pickup** once before the 30-second plan expires. Keep the page focused and supervise the robot. Releasing the mouse does not stop motion. The controller rechecks the pose and observation before arming.
4. The shared arm controller holds the waist and measured left arm posture. Joint 20 stays passive with zero gains and torque. Only the right arm approaches and only the right Dex3 receives finger commands. After establishing an unloaded baseline, the controller requires opposing contact for at least four distinct samples and 250 ms before requesting a 55 mm lift. It checks contact during the lift and one-second hold, then requests a latched stop with the arm raised and finger targets closed. There is no automatic lowering, release, retraction or placement under the filter. A multi-task run may continue to the [read-only observation console](#observe-task-boundaries). **The latch ends active control.** Check visually for loss of grip or a dropped mug and follow the local recovery procedure.
5. **Stop robot**, Escape, loss of focus or heartbeat, stale telemetry, lost video or contact loss during the lift or hold request a stop. Browser heartbeats expire after 500 ms and a DGX watchdog monitors command gaps against 100 ms. The Jetson walking watchdog does not cover these arm commands. Use the physical stop in an emergency or if a stop is unconfirmed. Follow the local recovery procedure. There is no automatic restart.

The optional [Astra guidance and review](shared-pickup.md#what-astra-decides) send additional images and telemetry to the model. Both options have been exercised in MuJoCo only. With `--guide`, the station asks for a single `continue` or `stop` decision during the open-hand approach. A veto, an invalid response, an observation older than 10 seconds or a missing approval at closure can stop the trial with the arm extended. The guide cannot alter the path or override local checks. Review the recovery procedure before any hardware evaluation.

With `--review`, Astra assesses four frames after a confirmed stop. A review cannot start a new motion. The optional decisions are saved as `approach-reply.json` and `review-reply.json` in the capture folder. Compare the requested commands with `motion.npz` and the available hand heights in the run directory. A visual assessment or a wrist displacement alone cannot establish sustained physical grip.

### Supervised level-table option

For the experimental corrected trial, use `./prometheus pickup --real_robot true --execute --level-table` in the supervised procedure above. Both pose buttons remain available. With the robot in its measured initial posture, independently measure the tabletop and pelvis origin from the same floor datum outside the motion envelope. Enter tabletop height minus pelvis height in millimeters. Use a positive sign if the tabletop is higher. Do not copy the camera estimate into the field. The vertical difference along gravity differs from the local pelvis-frame Z at the mug when the robot tilts. The server checks agreement within 4 mm at confirmation and again before arming. This is an experimental consistency threshold. A disagreement requires checking calibration and the reference points. The planner orients the collision plane using measured roll and pitch. A level plane alone cannot validate horizontal placement. Verify the rim and workspace independently.

### Diagnose grasp height without motion

Use `./prometheus pickup --real_robot true` and **Locate mug**. For each Shadow observation, the D435i estimates a dominant plane outside the mug, checks depth support around it and intersects the rim ray with the plane offset by the measured mug height. **Table Z at mug** is positive above the pelvis. Shadow uses this local height for the mug fit and a planning surface aligned to gravity. It checks for changes over 4 mm before accepting a preview. A failed plane fit yields pixels only. Fixed-profile execution retains the measured height.

**Level table Z at mug** assumes a horizontal table. Shadow fits the rim and wall in the original camera geometry, then projects both observations using the minimum rotation that aligns the tabletop normal with IMU vertical about the camera center. This adjusts all three coordinates for the preview. It cannot identify yaw, translation or IMU bias. Check the camera mount and pelvis reference independently. The level-table option applies the same alignment to physical planning without rewriting calibration. Shadow stores the plane and diagnostics in `depth-check.json` and the local depth image in `head-depth.png` when the wall diagnostic runs.

**Plan pickup with GPT-6.3** in Shadow reports the planned wrist and finger base heights above the configured table. The finger bases are joint origins, not contact points. For a physical trial that reaches closure, `hand-heights.json` in the run directory records forward kinematics from joint feedback at the start of closure, lift and hold when reached. These heights share the model and table reference. A completed cycle alone cannot establish an autonomous grasp.

### Pickup start tolerances

Before planning, check **Robot feedback**. The initial preset allows 0.150 rad of right shoulder pitch error and 0.140 rad on each other right arm joint. The maximum absolute right finger speed at the start is 0.180 rad/s. These defaults come from `limits.posture.initial_right_rad` and `limits.posture.initial_finger_speed_rad_s` in the selected YAML profile. They do not change commanded speeds or tracking limits. The console displays the readings and saves them under `pickup_start` in each capture's `observation.json`. **Locate mug** produces a preview. Only a fresh **Ready** plan permits operator confirmation.

## Adding feedback

- [real.py](../real.py) owns the trial state. Add read-only values in `Station.snapshot()` or publish a measurement with `Station.update()`. Keep blocking work away from the control loop.
- [station.py](../station.py) serves state at 4–10 Hz and the live camera at up to 25 Hz. The separate authenticated `GET /api/reference.jpg` returns the frame selected for GPT or a fresh still captured when the robot reports completion, if available. A still cannot satisfy the live camera interlock. The browser uses the URL fragment for the session header. HTTP actions never accept joint or torque targets.
- Edit [web/index.html](../web/index.html), [web/station.css](../web/station.css) and `updateReadings()` in [web/station.js](../web/station.js). No build step or external JavaScript library is required. Use the offline demo to inspect edits.
- [real_camera.py](../real_camera.py), [real_projection.py](../real_projection.py), [real_motion.py](../real_motion.py) and [real_bridge.py](../real_bridge.py) separate image acquisition, geometry, planning and transport. MuJoCo provides kinematics, geometric checks and gravity estimation. Live commands use measured state, with no simulator time stepping or access to simulated mug coordinates.
- Run `./prometheus test` for offline regression tests. The bridge tests use in-process mock sockets.
