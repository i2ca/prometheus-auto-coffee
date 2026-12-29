# Shared control for MuJoCo, Isaac Sim and Prometheus

[Workflow](workflow.md) · [Primitive protocol](primitives.md) · [Physical operator guide](real-robot.md) · [Prompts](../prompts/README.md)

The [workflow](../workflow.py) uses the same state machine, web console, Astra requests and local control across all three adapters. `--only-task 1` limits the run to the empty mug. Tasks 2–9 need bilateral commands to hold the left arm and hand fixed while the right side manipulates objects. They also require fresh, independent bench readings. Both simulators supply these capabilities. The current physical installation can hold the mug after task 1 and blocks further task motion. See [bench commissioning and instrumentation](bench-io.md).

## Try it on the simulator

After [installation](../README.md#run-from-a-fresh-clone), inspect the selection and choose one session. Both simulators start at rest. Add `--simulator isaacsim` to the commands below to try the [optional Isaac Sim adapter](isaacsim.md).

```bash
./prometheus --execute --list-stages

# Arm positioning and a read-only task 1 preview.
./prometheus --only-task 1 --enable-poses

# Supervised lift with optional approach guidance and review.
./prometheus --only-task 1 --execute --guide --review --video

# All enabled tasks in config.yaml.
./prometheus --execute
```

1. Open the full private **Operator console** URL if needed. Check **SIM**, **Live**, the measured arm position and the workspace. Each button requests its action directly. Complete the workspace checks before clicking.
2. Check both hands and the path, then select **Move to initial pose**. Supervise the motion and subsequent hold. To test the reverse direction, select **Return to rest pose**. Move back to the initial posture before continuing. See [arm positioning](#arm-positioning).
3. With `--execute`, wait for the controller to measure the tabletop at the initial posture. Select **Init tasks** once when enabled. This requests localization and planning with an authenticated Codex CLI and `gpt-6.3-astra`. A task 1 preview ends after planning.
4. **With execution enabled, motion starts automatically after validation.** Keep the original tab open while Astra processes observations. Supervise the grasp, the lift and every subsequent move. Check the actual grasp visually, since the mug can slip even with closed fingers.
5. The controller checks opposing pressure and fresh stationary evidence automatically in the raised hold. It advances through selected tasks without a separate confirmation. Follow the [task rows](workflow.md#state-transitions) to see which result is being checked.
6. Keep supervising during **Active hold**, even after the last task passes or a prerequisite blocks progress. Select **Stop robot** or press Escape with the console focused, then verify the stop. A stop can release a held object. The controller never automatically rearms.

For read-only observation, use `./prometheus --only-task 1 --no-execute --no-enable-poses`. A preview requires an already established initial pose. To test a different initial placement, start a fresh simulated session.

```bash
./prometheus --only-task 1 --execute --cup .260 -.065
```

`--cup X Y` specifies a simulated starting point in meters, X forward and Y left. The [default layout](workflow.md#right-handed-layout) puts the mug at (0.265, −0.055). The adapter places the mug. The planner must locate it from the camera on every attempt. A visible mug may be unreachable. For the current simulation fixture only, the tabletop is **58 mm** above the pelvis. In an actual trial the operator must measure this difference independently.

## Arm positioning

Both arm directions require a valid plane fitted to D435i depth and aligned to IMU vertical. The controller rechecks the tabletop before task motion. For pickup, it also checks local support near the mug. The same sensor-based geometry applies to later tasks. The console requires no height entry or confirmation. The controller never substitutes a configured tabletop height for a missing estimate.

The [trajectory planner](../pose_motion.py) and [50 Hz controller](../initial_pose.py) run locally for all adapters. From a measured rest or initial posture, the arms move together. Each hand passes near pelvis height, approximately level with the pelvis in the forward direction, with the hands spread to opposite sides. From rest, the arms then rise out to the sides before crossing the table edge. On return they withdraw above the table before descending past the pelvis. The controller checks the full path against a table model, robot geometry and an aligned depth observation before motion. The controller holds the measured waist position, leaves SDK joint 20 passive and sends no finger commands. Neither moving nor holding an arm requests Astra.

The table model assumes its nearest edge is at least 120 mm forward of the pelvis origin. Check this distance independently. Verify that both hands are empty and open and inspect the full route, including roughly 0.7 m to either side of the pelvis and the forward workspace. These dimensions describe the workspace to inspect. The actual swept volume depends on the measured robot, hands and setup. The head camera cannot see every obstacle. The physical route remains unverified. Hardware sessions with `--enable-poses` or `--execute` require local calibrated camera and measured bench profiles and reject overrides. See the [DGX checks](real-robot.md#initial-pose-on-prometheus).

The first arm command starts a continuous control session. **Holding** means the servo still commands both arms. Keep the original console tab open and connected through the move, the hold, planning and any subsequent return. Switching to the terminal or resizing the window leaves control active. The arm buttons request one direction at a time. In execution mode, **Init tasks** maintains the same supervision while control passes from the initial hold to the checked trajectory. The controller requests a stop if you select **Stop robot**, close or reload the page, lose the heartbeat or receive stale feedback. A control fault also requests a stop. Verify the latch before leaving the station. Use Ctrl+C to close an idle console.

## Shared arm planning

The [wrist solver](../arm_ik.py) serves pickup and all later Cartesian arm movements. It takes a position and orientation in the robot model's frame, starts from the previous joint solution and uses only the driven joints on the requested side. SDK joint 20 stays passive.

The [geometry checks](../arm_geometry.py) derive the arm chains and collision shapes from the model. When a candidate comes too close to the torso, legs, other arm or table, the solver uses any remaining freedom in the arm to improve separation. It considers the closest points of all affected pairs together, solves the original wrist target again, and verifies position, orientation, joint bounds and distances. It rejects infeasible paths. The solver cannot change a model command, move the other arm or change the grip to make a target fit.

The same geometry checks apply to the prescribed joint paths between rest and initial postures, and to measured feedback. Preflight uses the larger of `limits.workspace.planned_clearance_m` and `limits.workspace.measured_clearance_m`. The latter applies during execution. Equal values leave no extra planning margin for tracking error. The table and separate body branches require the full margin. Mechanically connected parts can have smaller spacing in the model's neutral pose. For those pairs the extra margin is capped at that intrinsic spacing. The native self-contact check remains active, including within the same arm and hand. Pose positioning also checks observed depth obstacles.

## What Astra decides

The operator initiates a trial. Model calls use the [Codex CLI](../gpt_cli.py) and consume quota. In a physical session the selected images and sensor readings leave the workstation when the operator requests model processing. Confirm permission to share them first.

| When | Model input and authority |
| --- | --- |
| Locate | The head RGB image. Astra marks the mug rim. Local code refines the rim and checks depth, calibration and surface geometry. |
| Plan | The same frame with the metric estimate, available depth fit, joint positions and velocities, IMU, pressure summaries and pickup limits. Astra returns `plan` with six numeric commands, or `stop` or `observe_again` with an empty command list. By default, up to two fresh observations can repeat localization and planning before motion. |
| During approach with `--guide` | At 55% of the first approach, the station requests one decision from a new frame, current proprioception and the earlier target. Only `continue` permits closure. A veto, invalid reply, observation older than 10 seconds or missing approval at the first closing command stops the trial. The guide cannot change the path. |
| Task 1 review with `--review` or on physical hardware | Four head images with hand and arm measurements show the scene before motion, at finger closure, during the planned hold and later with the same targets still active. Astra reports `lift_observed`, `no_lift` or `uncertain`. When review is enabled, only `lift_observed` permits completion. Physical pickup always requires this review, including on a commissioned bench. Review cannot issue motion commands. |
| Tasks 2–9 on an instrumented bench | A fresh head image, sensor feedback, requested result, permitted primitives, prior decisions and example batches. Astra can request motion, observe again, finish or stop. The controller verifies the result independently. |

### Automatic rim retries

During pickup planning, the controller can request another localization after a weak or ambiguous RGB rim fit or a rejected depth wall fit (insufficient arc, too few occupied sectors or excessive radial error). These attempts and Astra's `observe_again` requests share `limits.vision.max_observations` (three total by default, including the first capture). Each retry requires a newer RGB timestamp and changed depth from the same camera. It sends the new image to Astra, discards the previous proposal and rechecks the full plan. A retry can consume additional model quota.

The default acquisition deadlines under `limits.station` are 1.2 s for a new RGB image (`new_image_timeout_s`) and 0.8 s for changed depth (`new_depth_timeout_s`). The checkpoint verifier allows 1.0 s to acquire a fresh pair of observations (`observation_timeout_s`). The sensor freshness checks, heartbeat and motor watchdog continue to apply throughout.

For RGB-D pickup, the relevant thresholds are `limits.vision.shadow_min_support`, `shadow_min_score` and `shadow_min_score_gap`. The last one is the required score advantage over the best competing center farther away than `rival_distance_m`. See each rejected capture's `rim-rejection.json` for the fit and failing keys. An exhausted budget, a stop, lost supervision, a failed interlock or a model veto cannot start another attempt. The final motion handoff and movement never retry automatically.

## The six-command pickup profile

All adapters use the same [primitive protocol](primitives.md). Task 1 requires all four operations `pose`, `hand`, `shift` and `hold`. If you configure an allowlist with `primitives` or `--primitives`, it must include all four. The general bounds printed by `--list-primitives` describe the protocol. The station applies the stricter [pickup limits](../pickup_primitives.py) below to every plan.

The measured mug base is the origin for wrist poses. X points forward, Y left and Z up in table axes. The table shows wrist offsets for the 70 mm mug. The local profile adjusts the lateral offset for the measured diameter. Each pose keeps the wrist upright at zero roll, pitch and yaw relative to the tabletop.

| Step | Operation, side and frame | Required target | Requested seconds |
| --- | --- | --- | --- |
| 1 | `pose right mug` | Open the Dex3 while moving above the mug at (−110, −111, 157) mm | 0.90–1.08 |
| 2 | `pose right mug` | Lower beside the mug to (−110, −121, 83) mm by default, 68 mm to the right of the seating pose | 0.90–1.08 |
| 3 | `pose right mug` | Position the open fingers around the wall at (−110, −53, 57) mm | 0.90–1.08 |
| 4 | `hand right wrist` | Close to the specified seven Dex3 angles while holding the wrist still | 0.90 |
| 5 | `shift right table` | Translate the wrist by (0, 0, 55) mm after sustained opposing contact | 0.90 |
| 6 | `hold both table` | Maintain the raised grasp and existing support posture with empty arguments | 1.00 |

The step 2 wrist target uses `limits.motion.pickup_side_offset_mm` relative to the step 3 seating pose. The new default of 68 mm puts the wrist 20 mm farther to the robot's right than the previous 48 mm offset. For the 70 mm mug this changes Y from −101 mm to −121 mm. This revised approach has not been validated on hardware.

Astra chooses the duration of each of the first three poses within `limits.motion.pose_seconds`. The local planner enforces joint speed limits and scales each approach by the requested duration divided by the lower end of that range. The table shows the defaults, which permit up to 20% extra time. Closing and lifting can also take longer than the nominal values to satisfy local speed limits. The model cannot vary the order, wrist geometry, finger angles, contact threshold or lift distance.

Step 6 requests a one-second steady interval. At its end, the local servo maintains the exact final arm and hand targets, with gravity compensation based on current measurements. This continues through review, verification and the task boundary without another model command. The browser heartbeat and all control checks remain active.

The station validates the complete batch and computes the trajectory before authorizing motion. It rechecks the approved proposal, measured posture and scene before moving. The local 50 Hz loop tracks targets, checks geometry, joint feedback, camera freshness, operator heartbeat and opposing finger pressure, and requests a stop on control failure. It monitors contact throughout the lift and hold. The loop never waits for the model. A guide decision cannot override a local interlock or restart a stopped trial.

## From the raised mug to serving

The [sequence controller](../sequence_control.py) starts from the commanded lift endpoint. While Astra decides, the servo continues sending those targets. The controller checks the result of the preceding task before each new goal, including across a disabled task.

- During placement, the right hand keeps its grasp until the stand supports the mug. Astra receives the [rim offset from the filter axis](head-vision.md#task-2-placement-target) at each decision. Completion requires visual centering, independent support signals for the mug and filter stand, an upright empty mug, unloaded pads and right wrist clearance.
- During heating, the controller monitors seating, switch travel and heating state. Task 4 requires a `wait_until` request for `boiled` with at least `limits.process.heat_wait_s` elapsed (270 s by default), automatic cutoff and the heater off. The console must continue sending heartbeats throughout.
- The right middle finger presses the [button on top of the handle](head-vision.md#task-3-power-button-and-original-kettle-base). For pickup, the hand approaches from the right with the thumb clear of the button. The fingers then wrap through the handle. For tasks 5–7, `limits.motor.handle_closure_fraction` defaults to 1.0 because the handle bar is narrower than the mug. Mug tasks retain `hand_closure_fraction` at 0.85. Both profiles respect the configured joint ranges, speed and tracking limits. The controller uses the handle load, seating and attitude readings. Delivery checks include received volume, flow and spillage. The controller checks seating before changing finger targets to release the kettle.
- Task 7 requires a `wait_until` request for `drained` with at least `limits.process.drain_wait_s` elapsed (8 s by default), confirmation of drainage, stopped flow and the heater off. After drainage, opposite pads must contact the filled mug during transport. The final check uses support at the serving position, an upright mug, unloaded pads and measured delivery.

The [timed waits](workflow.md#heating-and-drainage) and independent checks require no numeric water temperature or scale weight. They leave motor temperature checks unchanged. A skipped task supplies no evidence. If an instrument or prerequisite is absent, a model reply cannot supply it. Read the [primitive decision cycle](primitives.md#decision-cycle) for details.

## Where to make changes

| Component | Responsibility |
| --- | --- |
| [Machine](../task_machine.py), [workflow](../workflow.py), [observations](../task_hardware.py) | Enforce task order, continued holds and measured checkpoints. |
| [Station](../real.py), [policy](../real_policy.py), [guide](../approach_check.py), [review](../pickup_review.py) | Coordinate live observations, model decisions and operator commands. The historical `real_` filenames also serve simulation. |
| [Local interpreter](../motion_control.py), [lift servo](../real_motion.py), [arm planner](../pose_motion.py), [positioning servo](../initial_pose.py) | Validate commands, solve IK, retime trajectories, enforce contact and motion limits and supervise position changes. |
| [Goal planner](../task_policy.py), [sequence controller](../sequence_control.py), [IK](../sequence_ik.py) | Supply feedback and examples to Astra for tasks 2–9, check entire batches and supervise both hands. |
| [Signals](../robot_signals.py), [limits](../config.yaml) | Define the common sensor and target checks. See the [configuration guide](real-robot.md#configure-pickup-limits). |
| [Robot I/O](../robot_io.py), [simulator registry](../simulators.py) | Pair one camera and body, bind calibration and carry arm targets, gravity compensation and stop requests. A future simulator must implement this interface. |

The controller consumes timestamped head RGB-D, 43 joint positions and rates, pelvis IMU, the 9 × 12 right Dex3 pressure array, thermal channels and bridge status. The v3 bridge provides passive left Dex3 feedback for diagnostics. A commissioned sequence requires fresh feedback from both hands and independent readings through the [bench receiver](bench-io.md). New maneuvers need shared sensing, bounded commands, local checks and independent verification. Keep placement, packet formats, rendering and dynamics in the I/O adapters.

## Evidence and limits

Both the [MuJoCo](../sim_body.py) and [Isaac Sim](isaacsim.md) adapters provide [aligned RGB-D with synthetic depth noise](../sim_camera.py), fixed-base dynamics and pressure estimated from pad normal forces. The mug is a free body moved by contact. The table also carries the filter, kettle, base and coffee container. Each simulator models the switch, heater, scale, handle sensors, fluid transfer and drainage. The controller reads the same scalar signals from [MuJoCo](../sim_appliance.py) or [Isaac Sim](../isaac_sensors.py). Ground-truth geometry stays in the adapter for offline checks. Heating and flow are approximations. Fluid transfer does not update rigid-body masses. The simulated handle button approximates the location on the real appliance. Its dimensions, travel and spring force remain unverified on hardware.

[Simulated telemetry](../sim_telemetry.py) supplies casing and winding readings for each of the 17 monitored waist and arm motors, along with the corresponding per-motor averages. The model starts at 25 °C and estimates heating and cooling from actuator effort and speed. It exercises the shared thermal interlock.

The [simulated Dex3 drive](../sim_dex3.py) applies the v3 firm-grip settings from the [Jetson launch script](sources.md#current-io-adapters) after the shared command limits. Each hand has seven additional pairs of synthetic thermal readings used internally by the drive. The proportional torque ceiling falls after sustained load and as a finger motor warms. Verify the installed bridge settings independently. On a stop, the simulated bridge holds measured angles on the previously commanded channels and removes arm feedforward. It sends no opening or lowering command. Gravity can reduce elevation and contact.

Both simulators start with the arms at rest and the stop circuit released. The fixed base approximates waist stabilization. The simulation omits physical startup, balance recovery, network timing and rearming. The assumed thermal constants, synthetic pressures, modeled passive wrist and camera geometry cannot validate physical temperatures, grip stability or collision clearance.

The [physical camera](../real_camera.py) and [bridge](../real_bridge.py) read the Jetson services. Each adapter validates its own camera and bench profile against the shared checks. The simulators share a separate synthetic contact record matching the default 1.922 kPa threshold. The physical adapter requires its own measured, operator-confirmed record before enabling a lift. Never copy simulator calibration or motor targets to the DGX.

Use the directory printed by the launcher to compare observations and decisions.

- `capture-NN/` contains the observation and available model artifacts. Compare `policy-request.json`, `policy-reply.json` and `plan.json` to inspect the proposal and accepted trajectory. Optional decisions appear in `approach-reply.json` and `review-reply.json`.
- `motion.npz` and `hand-heights.json` record available servo evidence and encoder-based heights. `--video` records the head stream to `head.mp4`.
- When the MuJoCo execution session closes, `simulation-metrics.json` records independent mug displacement if samples are available. Compare `last_controlled_displacement_mm` with `final_displacement_mm` to distinguish the raised hold from the position after the latch. This file never feeds planning or checkpoint decisions.

The [archived six-command trial](../demo/primitives/pickup.json), [head video](../demo/primitives/pickup.mp4) and [review frames](../demo/primitives/pickup-review.png) document an earlier synthetic experiment. The 55 mm request is wrist travel. Actual mug displacement depends on contact.

Run offline checks with `./prometheus test test_robot_io.py test_sim_body.py test_task_hardware.py`. These tests compare model inputs and plans from identical sensor data, exercise MuJoCo contact and check task transitions without reaching the physical robot. For hardware transfer, start with [read-only observation](real-robot.md#open-the-console) and follow the [supervised procedure](real-robot.md#one-supervised-trial) only when separately authorized.
