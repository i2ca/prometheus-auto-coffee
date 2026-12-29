# Motion primitives for Prometheus

[LaTeX table for a paper](primitives.tex) · [Protocol and validator](../primitives.py) · [Local interpreter](../motion_control.py) · [Recorded decisions](../demo/primitives/coffee.json)

## Research question and scope

Can a visual model compose and revise a sequence of elementary hand and wrist commands using the same interface across manipulation tasks? The experimental unit is one goal, from a verified initial condition to an independently checked result. A primitive is one bounded request to the local controller. A planner decision can contain several primitives. A coffee task may take several decisions.

The operator chooses the goals and their order. GPT-6.3 Astra interprets the images and feedback, proposes numerical commands and assesses the result. The local controller checks feasibility and contact, computes joint trajectories and drives the servo. The device adapter supplies observations and accepts local targets. The current implementation supports the full MuJoCo scene and a more constrained RGB-D pickup station shared by MuJoCo and the physical G1.

```text
Goal + entry condition + result check
                 |
                 v
    Astra planner <------ head RGB, joints, tactile and appliance feedback
                 |                                      ^
          ordered commands                              |
                 v                                      |
    Local controller -----------------------------------+
    validation, IK, contact reflexes, limits            |
                 |                                      |
                 v                                      |
    Device adapter -------------------------------------+
    MuJoCo scene / RGB-D simulation / physical Prometheus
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
| `wait_until` | `both`, named signal | `[]` | Maintain the targets until a sensor condition becomes true. Fail if the timeout expires. |

Lengths use millimeters and time uses seconds. Table axes are X forward, Y left and Z up. Wrist rotations use extrinsic XYZ Euler angles in degrees, equivalent to $R_z(yaw)R_y(pitch)R_x(roll)$. Dex3 angles use radians in the order thumb 0–2, middle 0–1, index 0–1. The local port receives meters and rotation matrices. The controller adds shifts to the commanded wrist pose. It reports both measured and commanded poses to expose tracking error.

A named frame translates the origin and retains table axes. In the full scene, `table` starts at the table height on the robot's vertical reference axis. `mug`, `grounds`, `switch` and `lid` are image-derived XY landmarks projected to the tabletop. The measurement of `lid` before lifting remains the original base reference. `serve` is the configured destination. Stored origins do not track moving objects. The RGB-D station uses a measured mug base and can account for table tilt relative to the pelvis.

### Rotation about a moving point

For `pivot`, the local interpreter evaluates a quadratic Bézier curve and the rotation about axis $k$ (0, 1 or 2 for X, Y or Z). The vector $v$ points from the wrist to the selected tool point in table axes at zero rotation. With $u$ the time-scaled progress, $O$ the frame origin, and $R_0$ the zero-angle wrist orientation, the commanded pose is

$$
B(u)=(1-u)^2P_0+2(1-u)uP_c+u^2P_1,\quad
A(u)=R_k((1-u)a_0+ua_1)
$$

$$
p(u)=O+B(u)-A(u)v,\qquad R(u)=A(u)R_0.
$$

Use identical control points for a stationary pivot. For the kettle, the moving control point is the spout tip. The demonstration reverses the curve and angle endpoints to stop the pour. The interpreter rejects a discontinuity larger than 5 mm or 0.025 in the Frobenius norm of the rotation matrix difference at entry.

### Limits and capabilities

Run these offline to get the current machine-readable manifests.

```bash
./prometheus --list-primitives
./prometheus pickup --list-primitives
./prometheus --real_robot true --list-primitives
./prometheus --primitives shift,hold --list-primitives
```

The [registry](../primitives.py) specifies argument counts and reference types. The adapter narrows available hands, origins, signals and operations. The configuration can remove capabilities. It cannot grant a device operations it lacks. Removing `hand` also disables the optional seven finger angles in `pose`. The manifest printed before the run shows potential origins. During planning each request contains the available origins for that observation.

- A full-scene motion batch contains 1–10 commands. The protocol accepts 0.1–10 seconds per command, finite numbers, shifts of at most 300 mm, wrist angles within ±180° and finger angles within ±π. The port applies tighter joint and workspace limits. The full scene bounds average requested finger travel to 2.5 rad/s per joint and average requested wrist rotation to 1.5 rad/s. These simulation checks do not establish hardware speed limits. The simulator samples motion targets at 10 ms intervals and integrates physics at 2 ms. Its trajectory interpolation uses a quintic time law.
- `boiled` reports the appliance's automatic shutoff after boiling. `drained` requires less than 0.05 mL remaining in the filter. The simulator checks these signals at intervals of up to 40 and 100 ms respectively. They are simulated appliance measurements.
- The supervised station preflights exactly six commands. It permits only the right hand for the three `pose` commands, `hand` and `shift`, then a final `hold`. Geometry, closure, lift and loaded timings must match the calibrated envelope. Astra can vary each unloaded approach time from 0.90 to 1.08 s before local retiming. This is a narrower experiment than full-scene planning.

## Decision cycle

[run_goal](../task_policy.py) accepts a goal, a planning port, a decision budget and optional demonstrations. At each decision it sends a fresh head image, the current wrist poses, joint angles and rates, contact and appliance signals, capabilities, current verification result and previous decisions. It never sends simulator object transforms. The full Astra scene requests image landmarks from the head camera and refines them with calibrated projection and rim fitting. Only the offline local baseline uses the overhead camera.

| Planner action | Meaning |
|---|---|
| `act` | Propose an ordered batch. The entire message must validate before execution. The next round receives new feedback. |
| `observe` | Request another reading without movement. In a paused simulator this can yield the same image. |
| `finish` | Assess the result. The local goal predicate must independently agree before a checkpoint is written. |
| `stop` | End the task and block subsequent tasks. |

Only `act` contains commands. The default budget is eight decisions per goal, including completion. The model can change its next batch using feedback. The simulator probes IK on separate target buffers first. If preflight rejects a batch, the next observation includes the cause and indicates that no command ran. An error during motion stops the run. The controller never automatically retries a partial movement. The simulation clock pauses during inference. A local stop can interrupt a pending model call.

The [RGB-D station](shared-pickup.md) uses the same command validator and interpreter to preflight an entire plan before local consent. Its policy can also request another observation or stop. The optional in-motion `guide` check can veto closure. The optional post-stop `review` assesses evidence without permission to move. Real-time control does not depend on a cloud response. There is no physical motion driver for tasks 2–9. The [physical observer](real-robot.md#observe-task-boundaries) records operator confirmations separately.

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
# Replay the recorded Astra coffee decisions against fresh simulation. No network.
./prometheus test test_primitive_replay.py

# Use the deterministic local demonstrations and local vision.
./prometheus --execute --headless --policy local

# Run a new model trial with synthetic head images. These commands use Codex quota.
./prometheus --sim --execute --headless --policy astra
./prometheus --sim --only-task 1 --cup .315 -.175 --execute --policy astra --no-examples --headless
.venv/bin/python wrist_experiment.py --astra
```

Use `--no-examples` to remove sequence demonstrations from the full-scene policy. The pickup experiment still supplies calibration data, including the approximate flexion needed for the mug. This option does not disable the supervised station's constraints. Local mode always uses the demonstrations. Logs include the command batches, per-round inputs, schema, raw model replies and progress. Keep real captures private.

## Extending the system

1. **New goal.** Supply `Goal(id, title, requirement, result)` to `run_goal`. Define a measured `verified()` predicate and check the required start before planning. The [wrist experiment](../wrist_experiment.py) adds a goal without changing the coffee state machine. An ordered coffee task additionally needs a task entry, entry and exit checks and a compatible checkpoint.
2. **New primitive.** Add its argument layout and semantic checks to [primitives.py](../primitives.py), implement the local transform or sensor behavior in [motion_control.py](../motion_control.py), and opt in only on tested adapters. Test malformed arguments, unavailable devices, limits, cancellation and measured outcomes. Update this table and the web formatter.
3. **New simulator.** Register an explicit factory, display name, unique checkpoint format and capabilities in [simulators.py](../simulators.py). The factory receives the resolved options, run directory, cancellation event, frame callback and decision callback. It returns a context manager implementing the task port, `after` and `measurements()`. Implement the [motion port](../motion_control.py) and [planning observations](../task_policy.py) in the adapter. Convert coordinate conventions and units there. Reuse the same planner and verification semantics. The [registration test](../test_workflow.py) uses a synthetic factory.
4. **Isaac Sim.** A future adapter will need a matching scene, calibrated camera, joint and contact mapping, IK and control timing, appliance signals, and its own snapshots. Compare sensed trajectories and acceptance criteria across simulators. A MuJoCo snapshot cannot be loaded into Isaac Sim. Only `mujoco` is registered today. Selecting an unavailable backend fails without opening another device.
