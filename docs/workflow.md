# Run and resume the coffee workflow

[Setup](../README.md#run-from-a-fresh-clone) · [Configuration](../config.yaml) · [Shared controller](shared-pickup.md) · [Physical operator guide](real-robot.md)

One [state machine](../task_machine.py) runs the selected tasks on MuJoCo, [Isaac Sim](isaacsim.md) or the physical robot. The [workflow](../workflow.py) keeps the same camera, console URL, log directory and control session throughout the run. The adapter supplies measurements and command channels. A missing capability blocks the affected task.

## First run

Run the following from the repository root. The first two commands inspect the resolved settings without opening a device. The last starts the simulator selected in the repository’s [config.yaml](../config.yaml) and overrides its `execute: false` setting. The repository profile uses preboiled water and skips tasks 3 and 4. Use `--simulator mujoco` to select MuJoCo explicitly. See [handle switch operation](#operate-the-handle-switch-in-simulation) to enable heating.

```bash
./prometheus --execute --show-config
./prometheus --execute --list-stages
./prometheus --execute
```

1. Check **SIM**, the live camera, joint feedback, empty hands and workspace. The console opens without moving the robot or contacting Astra. With `--headless`, open the full private **Operator console** URL manually.
2. Both simulators start at rest. Select **Move to initial pose** and wait for the measured posture. Before starting, **Return to rest pose** reverses the movement. See [arm positioning](shared-pickup.md#arm-positioning).
3. Wait for the automatic tabletop measurement at the initial posture. Select **Init tasks** once when enabled. This shares observations with Astra and authorizes the enabled tasks in sequence. Motion can start as soon as the automatic checks pass.
4. Keep the original console tab open. Watch the task rows, **Thinking** timer and sensor feedback. The sequence needs no separate confirmation after the lift or at later task boundaries. Even after the final task, keep supervising until you select **Stop robot** or press Escape in the focused console and verify the stop.

The controller estimates the tabletop locally from D435i depth and the IMU without calling Astra. It rechecks the estimate before task motion, including when starting at a later task. The console requires no height entry or confirmation. On hardware, [verify the bench independently](real-robot.md#diagnose-grasp-height-without-motion) before selecting **Init tasks**. The legacy `--level-table` option is accepted for compatibility. A profile with `level-table: false` cannot disable estimation or the automatic checks.

For a lift-only session, use `./prometheus --only-task 1 --execute --video`. To test arm positioning and preview task 1 without executing it, use `./prometheus --only-task 1 --enable-poses`. In read-only mode, **Init tasks** can request a task 1 preview from a measured initial posture. A preview moves no joints and records no task completion.

## Camera views

Click the live image, the camera header or its numbered button to advance one view. The button also accepts Enter and Space. Each tab starts in color and returns to color after the last available view.

| View | What you see |
| --- | --- |
| **Head camera** | Color image with the current task's visual markers, including the [placement target](head-vision.md#task-2-placement-target). |
| **Head depth** | D435i optical depth. Warm colors are near and cool colors are far. The scale stays fixed from 0.25 to 0.85 m. Valid depths outside it use the endpoint colors. Black means missing or invalid depth, or image padding. |
| **Front camera** | A simulated view facing the robot, showing its arms and the coffee station. Isaac Sim can disable this view with `--no-front-camera`. |

The console skips unavailable views. While waiting for a requested view it can show the live head color image. The age indicator always refers to the head sensor. The camera selection affects only this display. Astra, motion checks and recordings keep using the original head stream. With `--video`, `head.mp4` contains head color without markers. A missing or stale head stream still interrupts supervision in every view.

## Right-handed layout

After the initial pose, only the right arm and hand manipulate objects. The controller holds the left side at its initial targets. Both arms still participate in the separate positioning moves.

The [layout shared by both simulators](../sim_fixture.py) uses meters relative to the pelvis. X points forward and positive Y points to the robot’s left. The observer facing the robot sees the sides reversed.

| Object | X | Y | Override in [config.yaml](../config.yaml) |
| --- | ---: | ---: | --- |
| Mug | 0.265 | −0.055 | `scene.cup` |
| Filter stand | 0.365 | +0.025 | `scene.filter-xy` |
| Kettle base | 0.455 | −0.160 | `scene.kettle` |

A null entry uses the fixture default. The mug handle faces left. The stand post leaves the right-hand approach clear. The kettle handle points right and 30° toward the robot. Its power button sits on the upper end of the grip near the lid. The coffee jar sits to the left of the filter. The [camera estimates](head-vision.md) supply the positions used for planning. Moving any object can change visibility, reach and clearance.

## State transitions

The order is fixed. Task 1 requires the ready posture, empty open hands and an upright empty mug in reach. Each later task requires the result of its immediate predecessor, including after a gap.

| # | YAML key | Required result |
| --- | --- | --- |
| 1 | `pick_up_mug` | Empty mug held upright above the table in the right hand. |
| 2 | `place_mug_under_filter` | Mug [visually centered on the stand](head-vision.md#task-2-placement-target), released and right hand clear. |
| 3 | `turn_on_kettle` | Heating started on the base and hand clear of the switch. |
| 4 | `wait_for_boil` | Minimum heating wait completed, automatic cutoff confirmed and kettle upright on its base. |
| 5 | `pick_up_kettle` | Kettle lifted upright by its handle after automatic cutoff and mug still under the filter. |
| 6 | `pour_water` | Coffee in the mug, flow stopped and kettle held upright. |
| 7 | `return_kettle` | Kettle on its original base, hand withdrawn, minimum drainage wait completed and drainage confirmed. |
| 8 | `pick_up_coffee` | Filled mug clear of the filter, upright in the right hand. |
| 9 | `serve_coffee` | Filled mug upright at the serving position, released and hand withdrawn. |

The console displays all nine rows. Expand a task to read its entry condition. A **skipped** row sends no commands and supplies no result. A **passed** row requires the local result check and a saved checkpoint. A blocked, failed or interrupted task prevents further progress. The console has no manual completion buttons.

### Control at a task boundary

After the [six-command lift](shared-pickup.md#the-six-command-pickup-profile), the controller checks opposing contact and fresh stationary measurements under active control. When task 2 is enabled and the necessary I/O is available, the sequence continues automatically while maintaining the raised grasp. If review is enabled, Astra must also report a visible lift. The physical adapter always requires this review.

For tasks 2–9 the [planning loop](../task_policy.py) sends Astra the next goal, head image, measurements, examples and previous decisions. The [local controller](../sequence_control.py) checks each proposed batch, including arm and hand limits, before dispatch. It tests the result independently of the model. For example, release requires support, and waiting for the kettle requires evidence of heating.

**Active hold** means the servo still sends the last approved targets at 50 Hz. This continues during model calls, between commands, after final completion and if a missing prerequisite blocks progress. With only the physical robot and head camera, a verified task 1 ends in a supervised hold. Passive left-hand telemetry from v3 grants no motion permission. Further tasks require [commissioned bilateral control and independent bench instruments](bench-io.md). Never start a second controller or enter the workspace during a hold.

Switching to a terminal or resizing the browser leaves control active. If the browser suspends the page or slows its timers, the heartbeat may expire. The controller requests a stop if you close or reload the page, the heartbeat expires, video or telemetry goes stale, or a control fault occurs.

Select **Stop robot** or press Escape with the console focused to end control. Verify the latch. Stopping can release a held object. The controller cannot rearm.

### Heating and drainage

The [sequence controller](../sequence_control.py) measures the elapsed time of each `wait_until` command. The minimum durations come from `limits.process` in the active [profile](../config.yaml).

| Task | Setting | Default | Required evidence |
| --- | --- | ---: | --- |
| 4 · Wait for the kettle | `heat_wait_s` | 270 s | Upright, seated kettle, automatic cutoff and heater off. |
| 7 · Return the kettle | `drain_wait_s` | 8 s | Upright, seated kettle, heater off, drainage confirmed and flow stopped. |

Each wait starts when its command begins. An early sensor signal cannot shorten the minimum time. If a required signal is still missing, the command can wait up to its timeout (at most 360 s). Loss of kettle support or an interrupted heating cycle can block progress sooner. Keep the console connected throughout.

The controller checks mug support and attitude, grip and release, delivered volume, flow and spills separately. Numeric water temperature and scale weight do not determine task completion. The motor temperature, contact and supervision checks stay active.

Skipping a task supplies no wait or measurement. A subsequent task still requires fresh evidence of the preceding result. For example, if heating is skipped, task 5 requires an independently established cutoff with a seated kettle and a supported mug under the filter.

## Select tasks in YAML or on the command line

A file selected by `--config FILE` replaces `config.yaml`. Omitted settings use built-in defaults. Omitting `tasks` enables all nine. An explicit section enables only the keys set to `true`. An empty `tasks: {}` selects none. For example, save this profile as `config/local/mug.yaml`.

```yaml
execute: false
video: true
tasks:
  pick_up_mug: true
  place_mug_under_filter: true
```

```bash
./prometheus --config config/local/mug.yaml --list-stages
./prometheus --config config/local/mug.yaml --only-task 1 --execute
./prometheus --config config/local/mug.yaml --no-place-mug-under-filter --no-video
```

- `--only-task 1` or `--only-task pick_up_mug` replaces the task selection. It uses the same controller, permissions and checks as a longer run.
- Individual switches such as `--pour-water` and `--no-pour-water` override one key. Use these separately from `--only-task`.
- `--start-at 4` or `--start-at wait_for_boil` filters out earlier tasks. It never enables a disabled task or creates the required starting state.
- To omit the kettle switch task, use `--no-turn-on-kettle` or the [assisted profile](../config/coffee-assisted.yaml). Inspect it with `./prometheus --config config/coffee-assisted.yaml --list-stages`. Task 4 still needs evidence of heating or automatic cutoff with the kettle seated. With the default cold scene, skipping the switch will block task 4. The simulator never injects a switch event.

### Operate the handle switch in simulation

To run the heating stages from a profile that skips them, keep tasks 1 and 2 enabled and start with cold water.

```bash
./prometheus --execute --turn-on-kettle --wait-for-boil --no-preboiled-kettle
```

The [task 3 example](../right_switch.py) guides Astra to move the right hand above the upper grip, press the button with the middle fingertip, then lift and withdraw. The simulated heater requires fingertip contact and actual button travel. Task 3 checks that heating started and the button was released. Task 4 requires the [minimum wait and automatic cutoff](#heating-and-drainage). The [switch geometry](../kettle_switch.py) approximates the scaled model and has not been measured on the physical appliance.

### Go from mug placement to kettle pickup in simulation

Keep tasks 1, 2 and 5–9 enabled. Set `tasks.turn_on_kettle` and `tasks.wait_for_boil` to `false` and `scene.preboiled-kettle` to `true`. For a single run with the other tasks enabled, use

```bash
./prometheus --execute --no-turn-on-kettle --no-wait-for-boil --preboiled-kettle
```

At **Init tasks**, the simulator runs the kettle's thermal model to automatic cutoff. The water then cools during motion and planning. Task 5 still requires evidence of cutoff, an upright and seated kettle with the heater off, and the supported mug under the filter. Task 6 requires a verified grasp and lift.

The [task 5 example](../right_kettle.py) approaches from the robot's right with straight fingers, even when the hand has just released the mug. Astra gets a new image and contact readings above the handle before descent and another observation after closing the grasp. The switch motion is optional for this approach.

## One device per run

After [installing Isaac Sim](isaacsim.md), change only `simulator: mujoco` to `simulator: isaacsim` in the active profile. The flag `--simulator mujoco` or `--simulator isaacsim` overrides that choice for one session. A missing simulator dependency stops startup.

Use `--real_robot true` explicitly on the command line for a physical connection. YAML alone cannot select live hardware. Check the resolved arm positioning and pickup settings before connecting. On hardware, both `--enable-poses` and `--execute` require the [local camera calibration and measured bench](real-robot.md#private-station-files) and reject `--calibration` and `--bench` overrides. The following previews open no device.

```bash
./prometheus --start-at 2 --list-stages
./prometheus --simulator isaacsim --execute --list-stages
./prometheus --real_robot true --start-at 2 --list-stages
./prometheus --real_robot true --only-task 1 --show-config
```

| Setting | Available actions |
| --- | --- |
| `--no-execute --no-enable-poses` | Read-only observation. Task 1 preview requires a measured initial posture. |
| `--enable-poses` | Direct arm commands, active holds and a task 1 preview. Requires task 1 without a checkpoint and excludes `--execute`. |
| `--execute` | Arm positioning followed by the selected sequence, subject to available I/O and measured prerequisites. The current robot and camera installation supports task 1 only. |

A fresh execution can start later on an instrumented adapter only with empty hands at the initial pose and an independently prepared bench that already satisfies the previous task’s result. A later start cannot recreate a held mug or kettle. The cold default scene supports only `pick_up_mug` as a first task. On the current physical installation without commissioned bench I/O, a later start provides read-only observation. Review the [physical operator guide](real-robot.md) before using the DGX.

## Resume a simulation

All adapters use `prometheus-observation/1` references. A checkpoint contains a timestamp, camera intrinsics and depth digests, stop status and measured pose. A verified lift uses source `supervised_hold` with `stop_latched: false`. Subsequent instrumented tasks use `instrumented_hold`. The reader also accepts earlier `supervised_pickup` references recorded with the stop latched.

**Resume is read-only.** A checkpoint cannot restore physics, replay targets, grant motion or recreate a grasp. Each simulator starts a fresh scene. For example, a saved raised-grip reference will fail comparison against the rest pose.

For a previously recorded observation, replace the example directory below with the actual path. Use the command only if the live scene and posture already satisfy the entry condition.

```bash
./prometheus --only-task 2 --resume runs/sim-coffee-EXAMPLE/checkpoints/01-pick_up_mug.json
```

The checkpoint must match the backend, station and immediate predecessor of the first selected task. The operator checks the scene and the controller compares fresh measurements against the reference. An explicit resume cannot skip an intermediate result. For an independently established starting condition without a file, see the restrictions on `--start-at` above. Older full-scene simulation snapshots are incompatible.

## Logs and timing

The launcher prints `runs/sim-coffee-…` or `runs/real-coffee-…`. The directory contains `events.jsonl`, the final `report.json`, `checkpoints/NN-task.json` for recorded tasks and any [task 1 evidence](shared-pickup.md#evidence-and-limits). For later tasks, inspect the numbered decision folders under the task key. The files include the submitted observation, prompt, model reply and any execution progress. Keep the URL, captures, reports and calibration private.

The amber **Thinking · mm:ss** timer measures the current Astra request. Inference can take longer than the motion itself. The controller runs its servo locally. Both simulators continue sampling while the operator or Astra considers an observation. With `--video`, `head.mp4` records fresh head frames at up to 10 Hz, including waits when frames are available. Camera gaps are omitted. Use Ctrl+C in the terminal to close an idle console after reviewing the results.
