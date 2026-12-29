# Motion primitives for Prometheus

[LaTeX table for a paper](primitives.tex) · [Protocol and validator](../primitives.py) · [Local interpreter](../motion_control.py) · [Recorded decisions](../demo/primitives/coffee.json)

## Research question and scope

Can a visual model compose and revise a sequence of elementary hand and wrist commands using the same interface across manipulation tasks? The experimental unit is one goal, from a verified initial condition to an independently checked result. A primitive is one bounded request to the local controller. A planner decision can contain several primitives. A coffee task may take several decisions.

The operator chooses the goals and their order. GPT-6.3 Astra interprets the images and feedback, proposes numerical commands and assesses the result. The local controller checks feasibility and contact, computes joint trajectories and drives the servo. The device adapter supplies observations and accepts local targets. The [current workflow](workflow.md) uses the same measured RGB-D profile and supervised task 1 envelope across all three adapters. The instrumented bench can expose all six operations below. With only the physical robot and camera, task 1 ends in an active hold. Later tasks require [commissioned bilateral control and fresh bench measurements](bench-io.md). Only the right hand manipulates objects.

```text
Goal + entry condition + result check
                 |
                 v
    Astra planner <------ head RGB-D, joints, tactile and health feedback
                 |                                      ^
          ordered commands                              |
                 v                                      |
    Local controller -----------------------------------+
    validation, IK, contact reflexes, limits            |
                 |                                      |
                 v                                      |
    Device adapter -------------------------------------+
    MuJoCo / Isaac Sim / physical Prometheus
```

## Command contract

The protocol identifier is **prometheus-primitives/1**. A motion command contains exactly five fields. For example, the following command requests an 85 mm vertical translation in 1.5 seconds.

```json
{"op":"shift","side":"right","frame":"table","args":[0,0,85],"seconds":1.5}
```

| Primitive | Side and frame | Ordered arguments | Interpretation |
|---|---|---|---|
| `pose` | One hand, named origin | `x,y,z,roll,pitch,yaw` and optionally seven finger angles | Place the wrist at an absolute pose, optionally moving the fingers in synchrony. Omitted fingers retain their targets. |
| `shift` | One hand, `table` | `dx,dy,dz` | Translate the preceding wrist target along the table axes. Retain its orientation and finger targets. |
| `hand` | One hand, `wrist` | Seven finger angles | Change fingertip configuration at a fixed wrist target. Opening and closing use this same operation. |
| `pivot` | One hand, named origin | `P0[3],Pc[3],P1[3],v[3],rpy0[3],k,a0,a1` | Rotate the wrist while keeping a selected point on the grasped tool on a specified curve. Retain finger targets. |
| `hold` | `both`, `table` | `[]` | Maintain the current targets for a bounded interval. |
| `wait_until` | `both`, named signal | `[]` | Maintain the targets until the minimum wait has elapsed and the required sensor condition holds. Fail if the timeout expires. |

Lengths use millimeters and time uses seconds. Table axes are X forward, Y left and Z up. Wrist rotations use extrinsic XYZ Euler angles in degrees, equivalent to $R_z(yaw)R_y(pitch)R_x(roll)$. Dex3 angles use radians in the order thumb 0–2, middle 0–1, index 0–1. The local port receives meters and rotation matrices. The controller adds shifts to the commanded wrist pose. Measured joints and commanded wrist poses make tracking error observable.

A named frame translates the origin and retains table axes. In the instrumented sequence, `table` starts at the table height on the robot's vertical reference axis. `mug`, `grounds` and `switch` are image-derived XY landmarks projected to the tabletop. The [switch example](../right_switch.py) adds the height of the button on top of the handle and the wrist-to-fingertip offset. `kettle_base` is the original base center [inferred from the handle button while the kettle is seated](head-vision.md). `serve` is the requested destination, currently (315, −335) mm in table coordinates. Stored origins do not track moving objects. The RGB-D station uses a measured mug base and can account for table tilt relative to the pelvis.

### Rotation about a moving point

For `pivot`, the local interpreter evaluates a quadratic Bézier curve and the rotation about axis $k$ (0, 1 or 2 for X, Y or Z). The vector $v$ points from the wrist to the selected tool point in table axes at zero rotation. With $u$ the time-scaled progress, $O$ the frame origin, and $R_0$ the zero-angle wrist orientation, the commanded pose is

$$
B(u)=(1-u)^2P_0+2(1-u)uP_c+u^2P_1,\quad
A(u)=R_k((1-u)a_0+ua_1)
$$

$$
p(u)=O+B(u)-A(u)v,\qquad R(u)=A(u)R_0.
$$

Use identical control points for a stationary pivot. The archived kettle demonstration uses the spout tip as its moving control point and reverses the curve to stop the pour. The [right-handed example](../right_kettle.py) uses a sequence of wrist poses to tilt the kettle over the filter and level it again under load. The interpreter rejects a discontinuity larger than 5 mm or 0.025 in the Frobenius norm of the rotation matrix difference at entry.

### Limits and capabilities

Run these offline to get the current machine-readable manifests.

```bash
./prometheus --list-primitives
./prometheus --real_robot true --list-primitives
./prometheus --primitives shift,hold --list-primitives
```

The [registry](../primitives.py) specifies argument counts and reference types. The [task 1 profile](../pickup_primitives.py) requires `pose`, `hand`, `shift` and `hold` on every adapter. The [instrumented sequence](../sequence_control.py) restricts operations by task and available measurements. It exposes only right-hand movement for both the mug and the kettle. Task 4 accepts only `hold` and `wait_until`. The side `both` denotes a stationary hold or wait. A configuration allowlist can remove operations. It cannot enable missing I/O.

The protocol accepts up to ten commands per batch and normally requests 0.1–10 seconds per command. The instrumented bench alone permits a longer `wait_until` timeout, up to 360 seconds. It must cover the configured minimum wait. The servo continues locally while waiting. The timeout does not extend motion durations.

The [timed waits](workflow.md#heating-and-drainage) use `limits.process.heat_wait_s` (270 s by default) for `boiled` in task 4 and `limits.process.drain_wait_s` (8 s) for `drained` in task 7. A `hold` cannot satisfy either wait. The controller checks automatic cutoff, support, grip, flow, spills and drainage independently of elapsed time. Numeric water temperature and scale weight are not required. Motor thermal limits remain active. Skipped tasks supply no result or elapsed wait.

The [task 1 plan](shared-pickup.md#the-six-command-pickup-profile) contains three right-hand poses, a right-hand finger command, a right-hand shift and a final hold. Geometry, closure, lift and loaded timings must match the calibrated envelope. Astra can vary each unloaded approach time from 0.90 to 1.08 seconds before local retiming. See [limits](../config.yaml) for units and the values used by the local controller.

## Decision cycle

1. The operator selects the tasks and establishes the measured initial posture using the [shared arm controls](shared-pickup.md#arm-positioning). In an execution session, **Init tasks** requests the entire enabled sequence. In preview mode, the same button can request a task 1 plan without executing it.
2. The [workflow](../workflow.py) obtains the required bench landmarks for the selected tasks. For task 1, [localization](../head_vision.py) requests the mug rim from a fresh head image and checks the RGB fit against aligned depth. [Astra](../real_policy.py) can propose the six-command plan, request another observation or stop. Rejected depth wall fits and weak or ambiguous RGB fits share the [same retry budget](shared-pickup.md#automatic-rim-retries) as model requests. The default maximum is three observations, including the initial capture.
3. The [lift controller](../real_motion.py) checks the proposal, inverse kinematics, joint limits and table clearance, then repeats scene and posture checks before moving. Approach guidance can veto closure. The finite `hold` ends with the mug raised. The servo maintains the same targets during verification.
4. Task 1 requires continued opposing contact and fresh stationary measurements. A bench with support sensors also checks that the empty mug is upright and unsupported. When review is enabled, Astra must report `lift_observed`. A physical lift always requires review.
5. For tasks 2–9, [run_goal](../task_policy.py) sends the current head image, measured state, capabilities, prior decisions, numerical examples and independent verification status. On each round Astra may `act`, `observe`, `finish` or `stop`. The default budget is eight decisions per goal. A rejected preflight can inform the next decision without sending any part of the rejected batch.
6. [Local IK](../sequence_ik.py) checks and retimes the proposed path. The servo tracks targets at 50 Hz, enforces limits and checks contact. A `finish` decision requires an independently verified result. The [state machine](../task_machine.py) checks that result and saves evidence before advancing.
7. The servo maintains its last targets through planning, task transitions, an unmet prerequisite and final completion. Keep the initiating tab open and connected. Select **Stop robot** or press Escape with the console focused, then verify the stop. Loss of the heartbeat or a control fault also requests a stop.

The right-hand [mug](../right_skills.py), [switch](../right_switch.py) and [kettle](../right_kettle.py) examples provide numerical guidance to Astra. The workflow executes only validated model proposals. A demonstrated strategy in the prompt is an experimental input. Record it when comparing trials.

### Archived full-scene experiments

The [historical benchmark](../archive/full_scene.py) also used [run_goal](../task_policy.py), with a different motion port and privileged scene measurements for outcome checks. The operator workflow checks results through the adapter’s instrument readings. The archived videos and replies do not validate a fresh live-model trial of the current sequence.

The earlier scene accepted batches of 1–10 commands with 0.1–10 seconds per command, finite numbers, shifts of at most 300 mm, wrist angles within ±180° and finger angles within ±π. It bounded requested finger travel to 2.5 rad/s per joint and wrist rotation to 1.5 rad/s. It interpolated motion every 10 ms and integrated physics at 2 ms. `boiled` and `drained` were modeled appliance signals. These experimental limits and sensors do not establish physical capabilities.

## Recorded trials

These are individual synthetic trials, not estimates of a success rate. All files below contain simulation data. The full-scene task order and acceptance conditions are set by the experimenter. Claims about independent strategy generation must distinguish the following conditions.

| Trial | Inputs to the planner | Measured outcome |
|---|---|---|
| [Full coffee sequence](../demo/primitives/coffee.json) | Nine goals with numerical demonstrations, five separate head-image localization calls | 15 motion batches, 9 finish decisions, 71 primitive commands. All nine checks passed. The mug received 99.95 mL with 0 mL of modeled spill in 63.01 simulated seconds. |
| [Displaced mug](../demo/primitives/mug-no-examples.json) | No sequence example. Mug at (315, −175) mm. The model received hand geometry, a flexion range, clearance guidance and contact criteria. | The model requested 85 mm of lift. The mug finished 82.69 mm above the table with three fingers in contact. |
| [Independent wrist goal](../demo/primitives/wrist.json) | No examples. Only `shift` and `hold` enabled. | The model chose both commands and evaluated the new observation. Vertical displacement was 24.99 mm for a 25 mm goal. |
| [Supervised station](../demo/primitives/pickup.json) | Synthetic RGB-D, measured joints, IMU and pressure, constrained six-command sequence | The final measured rise was 48.77 mm for a 55 mm target. The last command maintained a raised grip. |

In the full sequence, **all 71 numeric commands matched the demonstrations** after flattening the batches. Astra split placement into two batches to check support before opening the hand. The run demonstrates visual localization, feedback and verification under guidance. The full sequence was recorded before the additional IK preflight and explicit mug geometry hints. The offline replay exercises the current checks against those recorded commands. It does not establish independent discovery of the kettle grasp or the complete coffee strategy.

The first displaced-mug attempt stopped on an unreachable waypoint. The later run included whole-batch IK preflight and extra guidance on lateral reach. These trials differ in their inputs. The independent wrist goal is a small transfer test in the same scene. Neither trial establishes generalization to unfamiliar kitchens. Simulated contact, heat and flow are simplified, and the liquid model does not measure slosh during transport.

### Reproduction

```bash
# Compare sensor-driven plans, feedback, fault handling and the live servo offline.
./prometheus test test_robot_io.py test_sim_body.py test_sim_telemetry.py test_workflow.py

# Replay the separate historical benchmark using recorded model replies.
./prometheus test test_primitive_replay.py

# Request a new supervised simulated trial. Planning consumes model quota.
./prometheus --only-task 1 --execute --cup .260 -.065 --video
```

## Extending the system

1. **New goal.** Define the task, its entry and exit evidence, allowed observations, operator rights and checkpoint in the common state machine. Validate any new motion envelope separately before enabling actuation on any device.
2. **New primitive.** Add its argument layout and semantic checks to [primitives.py](../primitives.py), implement local interpretation in [motion_control.py](../motion_control.py) and update the model contract, console and tests. Cover invalid arguments, missing sensing, cancellation and measured outcomes.
3. **New simulator.** Register an I/O provider in [simulators.py](../simulators.py). Supply setup and context-managed opening functions that return a [RobotIO](../robot_io.py) with the same camera, body, two-arm command and calibration contracts. Include sensor noise, sampling clocks, fault states, latch behavior and missing telemetry in the adapter. The provider receives no task or planning callback.
4. **Adapter example.** The [Isaac Sim provider](isaacsim.md) maps PhysX joint names to the 43-channel order, converts contact impulses into pressure readings and aligns RTX color and optical depth at the I/O boundary. Its [contract tests](../test_isaac_io.py) cover selection, sensor delivery, commands and stop behavior. A checkpoint identifies its backend and station.
