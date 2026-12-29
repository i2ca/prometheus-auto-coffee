# One Astra pickup controller for MuJoCo and Prometheus

[Head video](../demo/pickup/head.mp4) · [Four frames sent for review](../demo/pickup/review.png) · [Physical operator guide](real-robot.md)

Use `./prometheus pickup` for stage 1 development. The right hand grasps an empty mug, lifts it briefly and lowers it in place. There is no automatic release or return to rest. The original [five-stage demonstration](skills.md) has a separate controller. Placement, heating, kettle grasp and pouring still lack physical control.

## Try it on the simulator

After [installation](../README.md#run-from-a-fresh-clone), run from the repository root with an authenticated Codex CLI and access to `gpt-6.3-astra`.

```bash
./prometheus pickup --sim --execute --guide --review --video
```

For the same settings in YAML, run `./prometheus --config config/pickup-sim.yaml`. Use `--show-config` to inspect a profile before starting. See [Configure a run](../README.md#configure-a-run) for precedence and device changes.

1. Check **MuJoCo · Simulated pickup** in the local browser. If the browser does not open, use the entire private **Operator console** URL printed in the terminal.
2. Select **Plan pickup with GPT-6.3**. Inspect the marked rim, table, sensor feedback and proposed skills. **Locate mug** alone only previews a detection.
3. At **Ready**, tick the confirmation and click **Start simulated pickup** once within 30 seconds. Keep the tab focused. Escape or **Stop simulation** ends the trial. Losing focus or the heartbeat can stop it.
4. Wait for the stop and optional review. Inspect the result, then use Ctrl+C in the terminal to finalize the recording and independent simulation measurements. Start a new process for another trial.

To change the starting position and exercise the depth and IMU table alignment used on the DGX, run the following. Enter **58** in the independent table measurement field for this simulated fixture only.

```bash
./prometheus pickup --sim --execute --guide --review --video --level-table --cup .310 -.170
```

`--cup X Y` gives the simulator a position in pelvis meters, X forward and Y left. The default is (0.330, −0.190). The planning code has to find the mug again in the image. An unreachable placement can yield a detection without an executable plan.

| Session | Command |
| --- | --- |
| Preview the selection without connecting to any device | `./prometheus pickup --real --list-stages` |
| Simulated camera and planning | `./prometheus pickup --sim` |
| Physical camera and planning on the DGX, when authorized | `./prometheus pickup --real` |

The shipped profile selects **simulation**, including with `--execute`. Physical pickup requires `--real` or an explicitly selected physical profile. The flags are mutually exclusive. The simulator rejects hardware addresses and private bench or mount files. The physical adapter rejects `--cup`. There is no fallback between devices. `--headless` suppresses browser launch and still requires the web operator.

## What Astra decides

The operator initiates a trial. Model calls use the [Codex CLI](../gpt_cli.py) and consume quota. In a physical session the selected images and sensor readings leave the workstation when the operator requests model processing. Confirm permission to share them first.

| When | Model input and authority |
| --- | --- |
| Locate | The head RGB image. Astra marks the mug rim. Local code refines the rim and checks depth, calibration and surface geometry. |
| Plan | The same frame with the metric estimate, available depth fit, joint positions and velocities, IMU and pressure summaries. Astra can stop, ask for a fresh observation up to twice, or select a standard or 20% longer reach followed by a conditional lift. Each new observation repeats localization and planning. |
| During approach with `--guide` | One new frame and current proprioception, plus the earlier target. Astra can continue or veto the grasp. This runs concurrently with the open-hand approach. Missing, malformed or late approval stops the trial before closure. The observation expires after 10 seconds or at the first closing command, whichever comes first. |
| After the confirmed stop with `--review` | Four head images and corresponding hand and arm measurements. Astra reports `lift_observed`, `no_lift` or `uncertain`. The review is advisory and cannot trigger motion. |

The model selects bounded skills. The local 50 Hz loop tracks targets, checks geometry, joint feedback, camera freshness, operator heartbeat and opposing finger pressure, and requests a stop on failure. The controller requires sustained contact before requesting a 55 mm lift. It never waits for a model response to send a motor command or stop. A model decision cannot override any local interlock.

## Where to make changes

- [robot_io.py](../robot_io.py) pairs a head camera and a body once at startup. [robot_signals.py](../robot_signals.py) defines the timestamped RGB-D frame, 43 joint positions and rates in engine order, IMU, 9 × 12 Dex3 pressure array, health flags and common command limits.
- [real.py](../real.py) owns the shared station and operator authorization. [real_policy.py](../real_policy.py), [approach_check.py](../approach_check.py) and [pickup_review.py](../pickup_review.py) define model decisions. [real_motion.py](../real_motion.py) plans and executes from measured joints. These files serve both devices despite the historical names.
- [sim_camera.py](../sim_camera.py) and [sim_body.py](../sim_body.py) implement the MuJoCo sensors and actuators. [real_camera.py](../real_camera.py) and [real_bridge.py](../real_bridge.py) implement Jetson I/O. Hardware-specific presets are available only through the physical adapter.
- [test_robot_io.py](../test_robot_io.py) replays identical measurements, calibration and model replies through both adapters without contacting hardware. It compares the serialized policy input and motion plan byte for byte. [test_sim_body.py](../test_sim_body.py) checks both a successful contact lift and a missed grasp.

For a new maneuver, add the observation, bounded decision and feedback checks to the shared controller. Keep device-specific calibration, packet formats and dynamics in the adapters. Do not use simulated object coordinates in the controller.

To rerun the recorded decision sequence offline, use `./prometheus test test_sim_body.py -k station`. The tests regenerate RGB-D observations and physics, replay the model replies and exercise both approval and a veto before closure.

## Evidence and limits

The [recorded simulation](../demo/pickup/head.mp4) used the second command above with a live Astra session. The [estimate](../demo/pickup/estimate.json) was (308.98, −169.30) mm, 1.23 mm from the fixture position. Astra selected [standard reach and conditional lift](../demo/pickup/policy-reply.json), [continued](../demo/pickup/approach-reply.json) and [reported a visible lift](../demo/pickup/review-reply.json). The [independent MuJoCo measurements](../demo/pickup/simulation-metrics.json) show a 48.85 mm peak lift, 3.29 seconds above 40 mm and 8.65 mm of horizontal displacement after lowering. This is one trial.

The simulated mug is a free body, 70 mm across and 83 mm high. Motion comes from contact with the fingers. The model fixes the pelvis, constrains the passive left wrist, approximates finger friction and pressure from normal forces, and holds motor temperatures at 25 °C. Its synthetic depth noise, camera mount and 2 kPa contact threshold are simulation assumptions. Hardware performance, slip, heat and timing require separate evaluation.

Both devices log to the printed `runs/sim-*` or `runs/real-*` directory. Each `capture-NN/` contains observations, accepted estimates, model requests and replies, and any computed plan. After a trial, inspect `hand-heights.json`, `motion.npz` and optional `head.mp4`. The trace includes elapsed seconds, phase, joint feedback, IMU, raw pressure, contact deltas and requested right arm, finger and gravity targets before adapter limits. Only simulation writes `simulation-metrics.json` at session close. These measurements never feed back into planning.

For transfer, use the same revision on the DGX and keep its measured `config/local/` files private. Compare observations and plans first with `./prometheus pickup --real`. Follow the [supervised procedure](real-robot.md#one-supervised-trial) before any separately authorized motion. The new guidance and review have only been tested in simulation. Never replay simulated motor targets on the G1.
