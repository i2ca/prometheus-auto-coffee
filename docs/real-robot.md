# Physical Prometheus operator guide

[Setup](../README.md#run-from-a-fresh-clone) · [Workflow](workflow.md) · [Shared control](shared-pickup.md) · [Bench template](bench.example.json)

**Start with read-only observation.** The physical adapter is experimental. The integrated workflow has not been validated end to end on Prometheus. Task 1 supports two-arm positioning and a supervised right-handed empty-mug lift. Tasks 2–9 require bilateral hand commands and instrumented bench feedback unavailable on the current physical adapter. If selected after task 1, further motion is blocked while the active hold continues. Simulation results confer no physical permissions.

Before any separately authorized motion, follow the lab's G1 procedures and [Unitree guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). A trained operator must be beside the secured robot with exclusive control, a clear workspace and the physical stop in reach. A remote desktop cannot provide that stop. The browser relies on the network. The application has no independent balance, slip or comprehensive collision detection.

## Open the console

Check out the same revision on the workstation and the DGX. Keep the DGX's private station files in place. Run these previews from `~/humanoid/prometheus-auto-coffee`. They open no devices.

```bash
./prometheus --real_robot true --only-task 1 --show-config
./prometheus --real_robot true --list-stages
./prometheus --real_robot true --list-primitives
```

Physical access requires an explicit command-line selection. Use `--real_robot true`. Both `--real_robot` and `--real-robot` also mean true when used without a value. **A YAML profile can enable arm positioning or a supervised lift.** Inspect the resolved configuration, including any `--config FILE`. To observe an authorized live station with both types of motion disabled, use the following command.

```bash
./prometheus --real_robot true --only-task 1 --no-execute --no-enable-poses
```

In Shadow, check **REAL · Read only**, the intended Jetson address, live camera and **Robot feedback**. The default address is `192.168.123.164`. Set `--robot-host` to override it. Keep the full loopback URL, token, captures, calibration and runs private. The console uses an available port unless `--port` is set. `--headless` prints the URL and still requires the browser. Closing the page does not close the process.

Opening the page and using the local arm controls make no model calls. **Init tasks** can send camera images and measured state through the authenticated Codex CLI. Confirm permission to share these inputs first. In a read-only session, that button can request a task 1 preview from an established initial posture. **In an execution session, the same click also authorizes motion once the automatic checks pass.** There is no second confirmation. See [what Astra decides](shared-pickup.md#what-astra-decides).

## Required Jetson services

The DGX reads the team's [robot services](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/e21897adb7c79cac0839faae5da9a4f42364edcb/lerobot-ext/robo_g1). Use a trusted, dedicated robot network. The bridge's ZMQ protocol provides no session authentication. Keep the web port local. Synchronize the DGX and Jetson clocks.

| Transport | Purpose |
| --- | --- |
| ZMQ SUB 5555 | `cameras_wla_server.py` publishes `head_stereo_left`, timestamps and camera profile. The D435i stream needs aligned raw depth. |
| ZMQ SUB 6001, 6002, 6004, 6007 | The v3 bridge supplies body state, right Dex3 and pressure, mode, panic latch and physical button state. |
| HTTP GET 8095 `/estado.json` | The diagnostic panel supplies separate motor casing and winding temperatures. |
| HTTP GET 8095 `/cintura.json` | Check for busy pose or waist routines before acquiring the arms. The controller sends no pose requests to the Jetson panel. |
| ZMQ PUSH 6006 | Request a latched stop in a motion-enabled session. The console sends no rearm command. |
| ZMQ PUSH 6000 | `rt/arm_sdk` targets for both arms and the measured waist hold during positioning, lift and subsequent holds. No locomotion. |
| ZMQ PUSH 6003 | Right Dex3 commands during the supervised pickup and continued hold. No left-hand finger stream. |

### If the console is waiting for the head camera

Check the route, publisher, actual sensor profile and timestamps. The camera age limit defaults to 500 ms. For an authorized inspection, check the listeners on the Jetson.

```bash
# On the DGX
ip route get 192.168.123.164

# In the Jetson shell
ss -ltn '( sport = :5555 or sport = :6001 or sport = :6002 or sport = :6004 or sport = :6007 or sport = :8095 )'
```

The team's full Jetson launcher can change robot mode and publish motor commands. Leave service startup, shutdown and stop recovery to the local operator. Avoid restarting a running bridge to troubleshoot an image. For a camera-only check with port 5555 free, the Jetson operator can run the installed D435i publisher independently.

```bash
cd ~/Script_Prometheus_int
source ~/miniconda3/bin/activate
conda activate g1
python cameras_wla_server.py --sem-punhos --cabeca-realsense-como-zed --cabeca-realsense-enquadramento largo
```

Camera-only readout allows inspection of the live image. Without fresh joint feedback the console cannot request a task plan, check a path or record a task reference. Verify that `head_stereo_left` identifies the expected D435i. A ZED can share this key but requires its own calibration and supports preview only.

## Private station files

`./prometheus configure` creates a missing bench template offline with the shipped settings. Git ignores `config/local/`. Never replace a measured profile with simulator data. Keep manual measurement notes with the station.

| File under `config/local/` | Purpose |
| --- | --- |
| `bench.json` | Signed tabletop height relative to the pelvis, mug height and outside diameter in meters, and validated contact threshold in kPa. |
| `dex3-contact.json` | Operator-confirmed right Dex3 lift record for the same bench, mug, threshold and passive joint 20. |
| `head-d435i.json` | Matching color intrinsics, measured mount, camera identity, aligned depth and 0.001 m depth scale. |
| `head-zed.json` | Optional ZED calibration for read-only preview. |

For any physical motion, `--enable-poses` and `--execute` require `head-d435i.json` and `bench.json` under `config/local/`. Both reject `--calibration` and `--bench` overrides. Only read-only sessions without arm controls accept alternative paths. For `--execute` the [execution profile check](../real_config.py) also requires the approved right-hand record. The recorded setup uses a 70 mm diameter, 83 mm tall empty mug, tabletop 58 mm above the pelvis origin and 1.922 kPa opposing contact threshold. Verify the actual setup independently. A change to `limits.contact.validated_kpa` alone cannot validate a new grasp.

### D435i head mount in Shadow

Preserve an existing measured profile. If a station has no profile and live camera access is authorized, `./prometheus configure --real_robot true --read-d435i` reads intrinsics. The `largo` color image is 640 × 360 with padding to 640 × 480. Compare live intrinsics, camera identity and depth alignment. Verify the serial locally when the publisher omits it.

The active transform is `p_camera = R_camera_tronco @ p_torso + t_camera_tronco`. For optical axes expressed as columns of `R_torso_camera`, transpose the proper rotation and use `t_camera_tronco = -R_camera_tronco @ center_torso_m`. The projector applies the measured waist transform at capture time.

The [bundled URDF](../config/g1-d435i-mount.urdf) provides a nominal mount for Shadow. The offline `configure --d435i-urdf` importer operates on saved intrinsics. **`--replace` overwrites the existing transform.** A nominal transform cannot authorize arm positioning or a lift. Verify measured coordinates at several independent mug locations after a mount or sensor change.

## Measure and check a path without motion

In the read-only console, inspect camera age, stop circuit, starting pose, body and hand measurements, base tilt and temperatures. A latched stop can remain latched during observation. Keep the operator outside the motion envelope while checking geometry.

- The marker shows the last detected rim center. It does not track a moving mug. The controller checks reachability and clearance along the proposed trajectory. Check X forward, Y left and Z up against independent measurements. A pixel-only result cannot validate a mount or reach.
- Measure `table_z_m` from the pelvis origin, `mug_height_m` to the top rim and `mug_diameter_m` across the cylindrical body excluding the handle. Use the straight-sided, unbreakable empty mug with the handle to the robot's left. Keep `contact_kpa` null until validated. A positive `shadow_contact_kpa` candidate with null `contact_kpa` permits a preview.
- A read-only task 1 preview via **Init tasks** requires the measured initial posture and an open, unloaded right hand. The controller obtains a new localization, asks Astra for [six bounded primitives](shared-pickup.md#the-six-command-pickup-profile), checks the complete proposal and computes a trajectory from measured joints. Compare the captured image, `observation.json`, `depth-check.json`, `policy-reply.json` and `plan.json` when available. A Shadow plan cannot execute.

### Diagnose grasp height without motion

Shadow estimates the tabletop from D435i depth, checks local support near the mug and aligns the surface normal to IMU vertical around the camera center. The measured mug height defines the rim plane. **Level table Z at mug** is relative to the pelvis. Check fit quality and compare with independent measurements. A horizontal plane cannot resolve camera yaw, translation or IMU bias.

Execution normally uses the fixed bench profile. The experimental `--level-table` option applies the depth and IMU correction during execution. Measure the tabletop and pelvis origin independently from the same floor datum in the initial posture. Enter tabletop minus pelvis height in millimeters, positive when the table is higher. Never copy the displayed estimate. Enter the independent measurement before selecting **Init tasks**. The server checks agreement before motion, within 4 mm by default.

### Pickup start tolerances

The initial right shoulder pitch tolerance defaults to 0.150 rad, the other right arm tolerances to 0.140 rad and the right finger speed limit to 0.180 rad/s. The console displays current errors and limits. See `pickup_start` in `observation.json`. A recognized rest posture alone cannot authorize planning.

## Right Dex3 contact measurements

When separately authorized, `./prometheus dex3 --real_robot true` subscribes to port 6002. It measures unloaded pressure noise with the stationary open hand and writes samples under `runs/dex3-*/`. It cannot move the hand or stop another controller. Unloaded noise alone cannot establish a grasp threshold.

The `--guided` option is for the team's independently supervised bench procedure with an approved fixture, supported empty mug and no lift. Keep people clear of the hand. Never use fingers to load the pads. Three pairs of unloaded and established opposing contacts yield a candidate only when the ranges separate and a held-out pair confirms the separation. The tool never writes the lift threshold. Validate through the team's procedure. Pressure cannot establish payload or detect slip.

## Motor temperatures

The controller compares the bridge average of each motor with the diagnostic panel's casing and winding readings for joints 12–28. **Robot feedback** shows the peak of each channel. The peaks may belong to different joints. Expand **Motor temperatures · °C** to inspect both readings for each joint. The application defaults in `limits.thermal` warn at 60 °C casing and block motion at 75 °C casing or 90 °C winding. These are software thresholds.

Missing, stale, invalid or inconsistent readings block motion. The panel freshness limit defaults to one second and the allowed average discrepancy to 1 °C. The bridge monitor checks readiness during arm movement, position holds and the lift. A fault during active control requests a stop.

## Configure pickup limits

Edit `limits` in [config.yaml](../config.yaml) or the file selected with `--config`. Restart the station after changes. A partial profile inherits built-in defaults for omitted keys. A vector replaces the whole corresponding vector. Inspect the result offline with `--show-config`. The same numerical checks apply on the physical robot and in both simulators.

| Check | Groups under `limits` |
| --- | --- |
| Starting posture, motion and drift after capture | `posture`, `capture` |
| Table geometry, clearance and supported mug dimensions | `workspace`, `mug` |
| Landmark confidence, rim, depth and table fitting | `vision`, `depth`, `table_fit` |
| IK, speed, tracking, contact and motor targets | `motion`, `contact`, `motor` |
| Sensor freshness, command watchdog and heat | `telemetry`, `bridge`, `thermal` |
| Measurements, plan lifetime, heartbeat and display | `station`, `console` |

## Initial pose on Prometheus

**The new two-arm trajectory has not been validated on the physical robot.** The [shared planner](../pose_motion.py) needs the calibrated D435i profile in `config/local/head-d435i.json` and the measured tabletop height in `config/local/bench.json`. Verify the mount, aligned depth, bench geometry and measured starting posture first. The Jetson panel supplies diagnostics and a busy check. It does not run the trajectory. Do not run another pose routine or controller concurrently.

The planner assumes the table edge is **at least 120 mm forward of the pelvis origin**. Measure this independently. Inspect the entire swept volume in front of the robot and to both sides, including roughly 0.7 m on each side of the pelvis. The hands swing laterally outside the camera view. The modeled table and visible depth cannot establish that the route is clear. Do not proceed if the geometry or clearance is uncertain.

For separately authorized arm positioning without lift permission, use the following command.

```bash
./prometheus --real_robot true --only-task 1 --no-execute --enable-poses
```

1. Check **REAL · Arm poses and preview**, the Jetson address, fresh camera and feedback, Loco, motor health and the physical stop. Verify both hands are empty and open. The left hand has no finger telemetry in this application.
2. Check the path before each movement. In **Arm position**, select **Move to initial pose** from measured rest or **Return to rest pose** from the measured initial position. Each button requests the motion directly. Returning invalidates any pickup plan. Each direction moves both arms together, holds the measured waist angles and leaves left wrist pitch (SDK joint 20) passive. The controller sends no finger commands during positioning.
3. Stay beside the secured robot and keep the original console tab open. **Holding** indicates an active 50 Hz servo, including after returning to rest and while waiting for Astra. The original tab renews the lease throughout the movement and hold. Switching to a terminal or resizing the window leaves control active. A page reload cannot take over the lease.
4. When finished, select **Stop robot** or press Escape in the focused console and check the independent latch status. The controller requests a stop if you close or reload the page, the heartbeat expires or feedback becomes invalid. Use the physical stop in an emergency or if a stop remains unconfirmed. Never retry an ambiguous request or rely on closing the tab. Follow the local recovery procedure before a new session.

The same [arm controls](shared-pickup.md#arm-positioning) are included in `--execute`. Do not combine `--enable-poses` and `--execute`. Selecting **Init tasks** in an execution session allows the controller to transfer the initial hold directly to the lift after planning and verification. A latched stop ends that possibility. The console never rearms the bridge.

## One supervised trial

Only after local authorization, independent measurements, read-only checks and agreement on a recovery procedure, close other idle sessions and open a fresh session on the DGX.

```bash
./prometheus --real_robot true --only-task 1 --execute --video
```

1. Check **REAL · Supervised motion** and the Jetson address. Check the workspace, physical stop, Loco mode, temperatures, initial pose and open right hand. If starting at rest, use the [arm controls](#initial-pose-on-prometheus) in this same session.
2. Before starting, verify the empty, unbreakable 70 mm mug and its handle on the robot’s left, the measured tabletop, clear workspace and exclusive control. Check localization in a separate read-only session first. If using `--level-table`, enter the independent height measurement.
3. Select **Init tasks** once. The controller requests localization and planning, validates the proposed path and repeats scene, posture and contact-readiness checks before moving. The shipped limits require RGB and depth centers within 15 mm in one capture and a repeatable rim within 4 mm across captures. Keep the original tab open. Releasing the mouse does not stop motion.
4. The controller supports the waist and measured left arm with joint 20 passive. The right arm and Dex3 perform the grasp. By default at least four distinct samples and 250 ms of sustained opposing contact are required before the 55 mm wrist lift. Contact checks continue through the lift and raised hold.
5. After the planned one-second hold, the same servo keeps sending arm and finger targets at 50 Hz. Supervise the automatic Astra review of four images and telemetry. The physical adapter requires a visible lift, continued opposing pressure and fresh stationary measurements. An uncertain result blocks progress. Inspect the actual mug and stop if you detect slipping or a discrepancy.
6. **A completed or blocked task can still have active motor control.** Continue supervision. On this physical adapter the controller sends no lowering, opening or retreat command after the lift. Follow the agreed local recovery procedure, select **Stop robot** or press Escape in the focused console, and verify the stop. **Stopping can release the mug.** The controller cannot rearm the robot.

The trial can stop if you close or reload the page, the heartbeat expires, feedback goes stale, video stops or the hand loses opposing contact during the lift or hold. Browser suspension or timer throttling can interrupt heartbeats. The default heartbeat lease is 500 ms and the command watchdog watches for 100 ms gaps. Use the physical stop in an emergency or when a stop is unconfirmed.

The optional [approach guide](shared-pickup.md#what-astra-decides) sends additional images and telemetry. It can veto closure or time out with the arm extended. The required physical lift review can block task completion but cannot change the motor targets. The integrated sequence has not been tested with a live model on hardware.

## Observe task boundaries

With all tasks selected, a successful physical lift reaches task 2 and blocks because the current bridge lacks the bilateral hand command channel and appliance measurements. The controller continues holding the raised mug. Do not start another controller or intervene in the workspace during that hold. End supervised control under the local recovery procedure, verify the stop and close the session before a separate observation.

For an authorized, later read-only start, use the following command.

```bash
./prometheus --real_robot true --no-execute --no-enable-poses --start-at 2
```

To compare a previous task 1 checkpoint, add `--resume runs/real-coffee-EXAMPLE/checkpoints/01-pick_up_mug.json` with the actual file from the same station and select **Init tasks**. The comparison cannot restore a grasp, enable motion or mark an external task as passed. The physical kettle switch differs from the simulated fixture. Skipping the switch cannot supply the missing temperature, seating or heating signals. See [state transitions](workflow.md#state-transitions).

## Adding feedback

Extend [Station.snapshot](../real.py) and [the workflow](../workflow.py) with read-only measurements from [RobotIO](../robot_io.py). Keep blocking work outside the servo. [The HTTP server](../station.py) exposes state, head frames and optional reference stills. A still cannot satisfy a live-camera check. Update [HTML](../web/index.html), [CSS](../web/station.css) and [JavaScript](../web/station.js) together. Use `./prometheus test` for offline regression tests.
