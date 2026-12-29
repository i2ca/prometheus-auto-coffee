# Run and resume the coffee workflow

[Setup](../README.md#run-from-a-fresh-clone) · [Default configuration](../config.yaml) · [Head video](../demo/workflow/head.mp4) · [Astra decisions](../demo/workflow/decisions.json) · [Measurements](../demo/workflow/report.json)

## First run

From the repository root, preview the selection, then run either the offline or the Astra simulation.

```bash
./prometheus --list-stages
./prometheus --config config/coffee-local.yaml
./prometheus --execute --video
```

The offline profile runs all nine tasks in the terminal. The last command opens a web console using the default Astra policy. Check the image and the starting condition, tick the checkbox and click **Start simulation**. **Stop simulation** or Escape cancels a running simulation. Use Ctrl+C in the terminal to close the console after inspection. With the shipped settings, `./prometheus` alone opens a preview.

### Motion and waiting time

In the web console, MuJoCo targets one second of motion per second of wall time. A slow frame can extend a movement. The simulator never speeds up to recover time spent waiting for Astra. The **Simulation time (s)** reading pauses while Astra locates a landmark or plans the next batch. The amber **Thinking · mm:ss** badge shows the elapsed wall time for that request. Each new request starts at zero, and refreshing the page keeps the current count.

Use `./prometheus --execute --policy local` to watch the same scene with offline examples and no model waits. Simulated runs with `--headless` run as fast as the computer allows. Video recordings follow simulated time and omit the pauses for inference.

## State transitions

The [machine](../task_machine.py) visits enabled tasks in this order, regardless of YAML key order. Each row starts from the preceding row's result. Task 1 starts with open hands, the ready posture and an empty, upright mug in reach. The links provide **MuJoCo** snapshots taken after each successful task on the default scene.

| # | Task key | Required result | Saved state |
| --- | --- | --- | --- |
| 1 | `pick_up_mug` | The right hand holds the empty mug upright **above the table**. | [01](../demo/workflow/checkpoints/01-pick_up_mug.json) |
| 2 | `place_mug_under_filter` | The mug rests under the filter. The right hand has released and withdrawn. | [02](../demo/workflow/checkpoints/02-place_mug_under_filter.json) |
| 3 | `turn_on_kettle` | The switch has started the heater. The hand is clear. | [03](../demo/workflow/checkpoints/03-turn_on_kettle.json) |
| 4 | `wait_for_boil` | Water has boiled and the heater has switched off. | [04](../demo/workflow/checkpoints/04-wait_for_boil.json) |
| 5 | `pick_up_kettle` | The left hand holds the hot kettle upright by its handle. | [05](../demo/workflow/checkpoints/05-pick_up_kettle.json) |
| 6 | `pour_water` | Coffee has reached the mug and the kettle is upright with flow stopped. | [06](../demo/workflow/checkpoints/06-pour_water.json) |
| 7 | `return_kettle` | The kettle rests on its original base, the left hand is clear and the filter has drained. | [07](../demo/workflow/checkpoints/07-return_kettle.json) |
| 8 | `pick_up_coffee` | The right hand has slid the filled mug clear of the stand and lifted it. | [08](../demo/workflow/checkpoints/08-pick_up_coffee.json) |
| 9 | `serve_coffee` | The filled mug rests upright at the serving point with the hand withdrawn. | [09](../demo/workflow/checkpoints/09-serve_coffee.json) |

The machine checks the entry condition, performs the task, checks the result and writes the checkpoint before advancing. `skipped` leaves the scene unchanged. A missing prerequisite blocks the sequence. A failure or interruption stops it without retrying. A new run must start from a verified state.

## Select tasks in YAML or on the command line

A named file replaces the repository profile. Missing options use built-in defaults. Omitting the entire `tasks` section enables all tasks. An explicit section enables **only** keys set to `true`. For example, save this as `config/local/mug.yaml` for a two-task experiment.

```yaml
execute: true
policy: local
video: true
tasks:
  pick_up_mug: true
  place_mug_under_filter: true
```

```bash
./prometheus --config config/local/mug.yaml --show-config
./prometheus --config config/local/mug.yaml --headless
./prometheus --config config/local/mug.yaml --no-place-mug-under-filter --no-video
```

Use `--only-task 1` or `--only-task pick_up_mug` to replace the entire selection. Individual flags such as `--pour-water` and `--no-pour-water` override one key. Use these separately from `--only-task`. `--start-at` filters out earlier tasks without enabling disabled ones. `tasks: {}` is a no-op.

**Switch assistance.** The [assisted profile](../config/coffee-assisted.yaml) disables task 3 and enables `human-kettle`. In simulation this supplies an external switch event once the mug is in place. Task 4 still waits for automatic cutoff. Without that event a cold kettle blocks task 4. On hardware the operator checks the actual kettle. The simulated event never affects the real device.

```bash
./prometheus --config config/coffee-assisted.yaml --policy local --headless
```

## Resume a simulation

`--start-at` selects work. `--resume` restores the scene. Starting task 2 with the mug on the table is blocked. To begin with the mug already raised, use the checkpoint for task 1. Choose one example below.

```bash
# Run just the placement from the recorded raised grip.
./prometheus --execute --policy local --headless --only-task 2 \
  --resume demo/workflow/checkpoints/01-pick_up_mug.json

# Resume the rest of the sequence with Astra from the boiling-water state.
./prometheus --execute --start-at 5 --resume demo/workflow/checkpoints/04-wait_for_boil.json

# Test the final handoff alone with the filled mug in the right hand.
./prometheus --execute --policy local --only-task serve_coffee \
  --resume demo/workflow/checkpoints/08-pick_up_coffee.json
```

With no explicit start, the first eligible task follows the checkpoint. A requested start at or before the saved task is invalid. The simulator restores the integration state, control targets, contacts, camera landmarks, heater and liquid state. The [loader](../task_checkpoint.py) checks the checksum, scene, compiled model and MuJoCo version. Use the same scene options that created the file. Regenerate the samples locally with the offline profile if the model changes.

Every run prints a new directory in `runs/`. A simulated workflow writes `report.json`, `checkpoints/NN-task.json`, per-round command records and optional Astra evidence in `decisions/` and optional `head.mp4`. The recording samples simulated time at 10 Hz and includes task boundaries. Inference delays do not advance physics. The [dedicated RGB-D pickup trial](shared-pickup.md) uses a different fixture for transfer experiments. Use task 1 of the full scene to generate checkpoints for task 2.

## One device per run

```bash
# Both commands preview the same selection offline.
./prometheus --start-at 2 --list-stages
./prometheus --start-at 2 --real_robot true --list-stages
```

The device defaults to MuJoCo. Use `--real_robot true` on the command line for the whole physical session. A YAML file alone cannot authorize a connection. `--sim` or `--real_robot false` selects simulation. A device change preserves the selected tasks and execution request. Check `--show-config` first, especially with a profile that enables execution. `--no-execute` disables supervised pickup execution. `--enable-poses` opens a separate physical preparation session and excludes execution.

**Physical capabilities.** Read the [operator guide](real-robot.md) first. Only task 1 has a physical motor controller. A single-task physical pickup opens the shared RGB-D station. With multiple tasks and execution enabled from task 1, a local operator must authorize the pickup. After the raised hold the controller requests a latched stop. This may reduce grip. Check the mug again. A valid measured reference and confirmed stop are required before the writable station closes and a separate read-only console opens. Each station prints its own URL and output directory. There is no automatic rearm.

A physical sequence starting later, or a multi-task run with execution disabled, observes externally performed tasks. The operator must confirm the actual start and completion of each task. The [observer](../task_hardware.py) checks live RGB-D, joints and IMU. It labels externally confirmed results `observed`. The current bridge lacks left-hand feedback and the real switch differs from the simulated fixture. The observer issues no motor commands and cannot independently establish the grip, water temperature or coffee volume.

For a physical restart, use `--start-at` with a locally verified starting state, or `--resume` with the physical observation of the immediate predecessor from the same station. A reference provides a comparison with fresh readings. It never populates motor targets. The two checkpoint formats are incompatible. There is no automatic fallback to simulation. Physical sessions require the console even with `--headless`, which prints the private URL without opening a browser.

## Where decisions and measurements come from

The [Astra planner](../task_policy.py) receives a head image, upper-body joint angles and rates, wrist targets and measurements, sensor feedback and the current goal. It proposes numerical commands and receives another observation after each batch. The local controller checks the plan, guards contact and evaluates the resulting state. The [web console](../demo/primitives/console.png) shows each requested batch under **Policy decisions**. See the [primitive catalog, adapter contract and experiment records](primitives.md).

Use `--list-primitives` to inspect capabilities. The YAML `primitives` list or `--primitives pose,hand,shift,hold` restricts them. The full-scene Astra policy receives [numerical demonstrations](../coffee_examples.py) by default. Use `--no-examples` to omit the sequence and `--max-decisions N` to bound calls to the planner per goal. Localization calls are separate. Astra mode requires a Codex CLI session with access to `gpt-6.3-astra`. It uses head RGB and calibration for visual landmarks. Local mode uses the overhead camera and deterministic examples through the same primitive interpreter. It makes no model calls.

The [current simulation](../demo/primitives/coffee.json) used 24 planning decisions and five head-camera localization calls. It finished with 99.95 mL in the mug. The simulator uses accelerated heating, simplified flow and a fixed pelvis. Its spill measurement concerns the modeled flow and does not measure sloshing during transport.

### Earlier checkpoint and video reference

The reference run finished in 63.01 simulated seconds with 98.24 mL in the mug and 0 mL of modeled spill. The [report](../demo/workflow/report.json) and [nine decisions](../demo/workflow/decisions.json) come from the Astra run. The [video](../demo/workflow/head.mp4) comes from an offline repeat with byte-identical checkpoint files at all nine boundaries. The report's `error_mm` measures distance from the filter axis, which increases when the mug is served. The final check uses the serving target, by default `[0.315, -0.335]` meters with X forward and Y left. Override it with `--serve-xy X Y` in simulation.
