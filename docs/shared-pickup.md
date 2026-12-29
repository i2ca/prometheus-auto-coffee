# One Astra pickup controller for MuJoCo and Prometheus

[Six-command simulation record](../demo/primitives/pickup.json) · [Head video](../demo/primitives/pickup.mp4) · [Astra review frames](../demo/primitives/pickup-review.png) · [Primitive protocol](primitives.md) · [Physical operator guide](real-robot.md)

Use `./prometheus pickup` to develop and calibrate task 1 on either device. The right hand grasps an empty mug and lifts it. **The last commanded pose keeps the mug raised and the fingers closed.** After a one-second hold, the station requests a latched stop. It sends no lowering, release or retraction commands. The latch ends active control and the mug can slip or fall. Verify the actual grasp before considering another task.

The default `./prometheus` opens the [nine-task workflow](workflow.md). Task 2 places a raised mug under the filter. MuJoCo can execute all nine tasks. On Prometheus, only task 1 has a motor controller. Tasks 2–9 record operator observations of externally completed actions. A multi-task physical run with execution disabled is read-only. If the run starts at task 1 with `--execute`, the supervised station closes after a confirmed stop and a valid measured reference. A [new read-only console](real-robot.md#observe-task-boundaries) then handles the remaining tasks. For pose preparation, use `--enable-poses` separately and restart without it before running the workflow.

## Try it on the simulator

After [installation](../README.md#run-from-a-fresh-clone), run from the repository root with an authenticated Codex CLI and access to `gpt-6.3-astra`.

```bash
./prometheus pickup --sim --execute --guide --review --video
```

For the same supervised trial using YAML, run `./prometheus pickup --config config/pickup-sim.yaml`. The `pickup` command selects this station. Omitting it selects the nine-task workflow with only the tasks enabled by that profile. Use `--show-config` to inspect the effective settings before starting. See [workflow configuration](workflow.md) for task selection and device changes.

1. Check **MuJoCo · Simulated pickup** in the local browser. If the browser does not open, use the entire private **Operator console** URL printed in the terminal.
2. Select **Plan pickup with GPT-6.3**. Inspect the marked rim, table, sensor feedback and proposed sequence of six commands. **Locate mug** alone only previews a detection.
3. At **Ready**, tick the confirmation and click **Start simulated pickup** once within 30 seconds. Keep the tab focused. Escape or **Stop simulation** ends the trial. Losing focus or the heartbeat can stop it.
4. Wait for the stop and optional review. Inspect the result, then use Ctrl+C in the terminal to finalize the recording and independent simulation measurements. Start a new process for another trial.

To change the starting position and exercise the depth and IMU table alignment used on the DGX, run the following. Enter **58** in the independent table measurement field for this simulated fixture only.

```bash
./prometheus pickup --sim --execute --guide --review --video --level-table --cup .310 -.170
```

`--cup X Y` gives the simulator a position in pelvis meters, X forward and Y left. The default is (0.330, −0.190). The planning code has to find the mug again in the image. An unreachable placement can yield a detection without an executable plan.

| Session | Command |
| --- | --- |
| List the supervised MuJoCo primitives offline | `./prometheus pickup --sim --list-primitives` |
| List the supervised Prometheus primitives offline | `./prometheus pickup --real_robot true --list-primitives` |
| Preview the selection without connecting to any device | `./prometheus pickup --real_robot true --list-stages` |
| Simulated camera and planning | `./prometheus pickup --sim` |
| Physical camera and planning on the DGX, when authorized | `./prometheus pickup --real_robot true` |

The default device is **MuJoCo**, including with `--execute`. Physical I/O requires explicit `--real_robot true` on the command line (`--real` remains a legacy alias). A YAML file alone cannot authorize a hardware connection. A profile can enable execution or presets, so check the resolved settings before selecting Prometheus. Use the shipped defaults for read-only Shadow. Keep simulator fixtures such as `--cup` separate from measured station files. There is no fallback between devices. In this pickup station, `--headless` suppresses browser launch and still requires the web operator.

## What Astra decides

The operator initiates a trial. Model calls use the [Codex CLI](../gpt_cli.py) and consume quota. In a physical session the selected images and sensor readings leave the workstation when the operator requests model processing. Confirm permission to share them first.

| When | Model input and authority |
| --- | --- |
| Locate | The head RGB image. Astra marks the mug rim. Local code refines the rim and checks depth, calibration and surface geometry. |
| Plan | The same frame with the metric estimate, available depth fit, joint positions and velocities, IMU, pressure summaries and pickup limits. Astra returns `plan` with six numeric commands, or `stop` or `observe_again` with an empty command list. Up to two fresh observations can repeat localization and planning before motion. |
| During approach with `--guide` | At 55% of the first approach, the station requests one decision from a new frame, current proprioception and the earlier target. Only `continue` permits closure. A veto, invalid reply, observation older than 10 seconds or missing approval at the first closing command stops the trial. The guide cannot change the path. |
| After the confirmed stop with `--review` | Four head images with hand and arm measurements show the scene before motion, at finger closure, during the raised hold and after the stop. Astra reports `lift_observed`, `no_lift` or `uncertain`. The review is advisory and cannot trigger motion. |

## The six-command pickup profile

Both adapters use the same [primitive protocol](primitives.md). The station requires all four operations `pose`, `hand`, `shift` and `hold`. If you configure an allowlist with `primitives` or `--primitives`, it must include all four. The general bounds printed by `--list-primitives` describe the protocol. The station applies the stricter [pickup limits](../pickup_primitives.py) below to every plan.

The measured mug base is the origin for wrist poses. X points forward, Y left and Z up in table axes. The table shows wrist offsets for the 70 mm mug. The local profile adjusts the lateral offset for the measured diameter. Each pose keeps the wrist upright at zero roll, pitch and yaw relative to the tabletop.

| Step | Operation, side and frame | Required target | Requested seconds |
| --- | --- | --- | --- |
| 1 | `pose right mug` | Open the Dex3 while moving above the mug at (−110, −111, 157) mm | 0.90–1.08 |
| 2 | `pose right mug` | Lower beside the mug to (−110, −101, 83) mm | 0.90–1.08 |
| 3 | `pose right mug` | Position the open fingers around the wall at (−110, −53, 57) mm | 0.90–1.08 |
| 4 | `hand right wrist` | Close to the specified seven Dex3 angles while holding the wrist still | 0.90 |
| 5 | `shift right table` | Translate the wrist by (0, 0, 55) mm after sustained opposing contact | 0.90 |
| 6 | `hold both table` | Maintain the raised grasp and existing support posture with empty arguments | 1.00 |

Astra chooses the duration of each of the first three poses within `limits.motion.pose_seconds`. The local planner enforces joint speed limits and scales each approach by the requested duration divided by the lower end of that range. The table shows the defaults, which permit up to 20% extra time. Closing and lifting can also take longer than the nominal values to satisfy local speed limits. The final hold lasts one second by default. The model cannot vary the order, wrist geometry, finger angles, contact threshold or lift distance.

The station validates the entire batch and computes the trajectory before offering a start button. It checks that the proposal still matches the plan at confirmation and again before motion. The local 50 Hz loop tracks targets, checks geometry, joint feedback, camera freshness, operator heartbeat and opposing finger pressure, and requests a stop on failure. It monitors contact throughout the lift and hold. The loop never waits for the model. A guide decision cannot override any local interlock or restart a stopped trial.

## Where to make changes

- [config.yaml](../config.yaml) defines the [pickup limits](real-robot.md#configure-pickup-limits) used by the station and the I/O adapters.
- [task_machine.py](../task_machine.py) defines the ordered tasks and their required results. [task_hardware.py](../task_hardware.py) records measured references and checks fresh observations on Prometheus. A physical reference cannot replay a pose or prove continued grip.
- [robot_io.py](../robot_io.py) pairs a head camera and a body once at startup. [robot_signals.py](../robot_signals.py) defines the timestamped RGB-D frame, 43 joint positions and rates in engine order, IMU, 9 × 12 Dex3 pressure array, health flags and common command limits.
- [real.py](../real.py) owns the shared station and operator authorization. [real_policy.py](../real_policy.py), [approach_check.py](../approach_check.py) and [pickup_review.py](../pickup_review.py) define model decisions. [motion_control.py](../motion_control.py) interprets the primitives. [real_motion.py](../real_motion.py) maps targets into the measured table orientation and plans and executes from measured joints. These files serve both devices despite the historical names.
- [sim_camera.py](../sim_camera.py) and [sim_body.py](../sim_body.py) implement the MuJoCo sensors and actuators. [real_camera.py](../real_camera.py) and [real_bridge.py](../real_bridge.py) implement Jetson I/O. Hardware-specific presets are available only through the physical adapter.
- [test_robot_io.py](../test_robot_io.py) replays identical measurements, calibration and model replies through both adapters without contacting hardware. It compares the serialized policy input and motion plan byte for byte. [test_sim_body.py](../test_sim_body.py) checks measured mug height at the end of a contact lift and tests a missed grasp.

For a new maneuver, add the observation, bounded decision and feedback checks to the shared controller. Keep device-specific calibration, packet formats and dynamics in the adapters. Do not use simulated object coordinates in the controller.

Run `./prometheus test test_sim_body.py -k station` offline. The tests regenerate RGB-D observations and physics, replay archived localization and guide approval, and supply a synthetic six-command proposal and review. A second case injects a guide veto before closure. The station rejects the earlier high-level policy format. No live model or physical robot is involved.

## Evidence and limits

The [current MuJoCo trial](../demo/primitives/pickup.json) used a synthetic RGB-D scene with the mug at (310, −170) mm and the tabletop 58 mm above the pelvis. Astra requested 0.90, 1.00 and 1.08 seconds for the three approaches. The guide returned `continue` and the review reported `lift_observed`. Independent MuJoCo measurements show **48.766 mm of mug lift at the final sample**, also the peak, and 2.036 seconds above 40 mm. The 55 mm request refers to wrist travel. The mug moves through finger contact.

The [archived head video](../demo/pickup/head.mp4) and [four review frames](../demo/pickup/review.png) come from an earlier trial using the [previous policy format](../demo/pickup/policy-reply.json). Its [separate measurements](../demo/pickup/simulation-metrics.json) show 48.82 mm of final lift. Neither simulation establishes how long a physical grip will last.

The simulated mug is a free body, 70 mm across and 83 mm high. Motion comes from contact with the fingers. The model fixes the pelvis, constrains the passive left wrist, approximates finger friction and pressure from normal forces, and holds motor temperatures at 25 °C. Its synthetic depth noise, camera mount and 2 kPa contact threshold are simulation assumptions. Hardware performance, slip, heat and timing require separate evaluation.

Both devices log to the printed `runs/sim-*` or `runs/real-*` directory. In the successful `capture-NN/`, compare `policy-request.json` (observations and limits), `policy-reply.json` (Astra's proposal) and `plan.json` (accepted `primitives`, retimed segments and joint targets). Optional decisions appear in `approach-reply.json` and `review-reply.json`. Each new observation uses a separate capture directory.

After a trial, inspect `hand-heights.json`, `motion.npz` and optional `head.mp4` in the run directory. The trace includes elapsed seconds, phase, joint feedback, IMU, raw pressure, contact deltas and requested right arm, finger and gravity targets before adapter limits. Only simulation writes `simulation-metrics.json` at session close. These measurements never feed back into planning.

For transfer, use the same revision on the DGX and keep its measured `config/local/` files private. Compare observations and plans first with `./prometheus pickup --real_robot true`. Follow the [supervised procedure](real-robot.md#one-supervised-trial) before any separately authorized motion. The new guidance and review have only been tested in simulation. Never replay simulated motor targets on the G1.
