# Prometheus Auto Coffee

This project studies Wozniak’s Coffee Test with Prometheus, I2CA’s Unitree G1 with Dex3 hands. One [nine-task state machine](docs/workflow.md) and one local web console run on MuJoCo, [Isaac Sim](docs/isaacsim.md) and the physical robot. Only the [I/O adapter](robot_io.py) changes.

**One click on Init tasks starts the selected sequence.** In either simulator, Astra can plan tasks 1–9 using camera images, measured feedback and motion primitives. The current physical installation has the robot and head camera. It supports arm positioning and a supervised right-handed lift of an empty mug. The v3 bridge can report left finger angles, but this installation has no verified bench instruments or authorization to command both hands. It holds the raised mug and blocks further motion. The optional [bench I/O adapter](docs/bench-io.md) requires separate commissioning and fresh instrument readings.

**The coffee tasks use the right hand throughout.** Both arms move for initial and rest positioning. The [default bench](docs/workflow.md#right-handed-layout) places the mug near the center, the filter slightly to the robot’s left and the kettle to its right.

The earlier [nine-task video](demo/workflow/head.mp4) and [Astra decisions](demo/primitives/coffee.json) document a separate simulation experiment with access to scene measurements. They provide no evidence of physical transfer or a live Astra run with this revision.

[Shared control](docs/shared-pickup.md) · [Operator guide](docs/real-robot.md) · [Primitive reference](docs/primitives.md) · [LaTeX table](docs/primitives.tex) · [Prompts](prompts/README.md) · [Original request](docs/initial-prompt.md) · [Sources and wikis](docs/sources.md)

## Try the nine tasks

After [installation](#run-from-a-fresh-clone), run these commands from the repository root. The [repository profile](config.yaml) starts with preboiled water and skips tasks 3 and 4. The following commands use MuJoCo with cold water and all nine tasks, without editing the profile. Add `--video` to record the head feed.

```bash
./prometheus --simulator mujoco --turn-on-kettle --wait-for-boil --no-preboiled-kettle --execute --show-config
./prometheus --simulator mujoco --turn-on-kettle --wait-for-boil --no-preboiled-kettle --execute --list-stages
./prometheus --simulator mujoco --turn-on-kettle --wait-for-boil --no-preboiled-kettle --execute
```

After the [optional Isaac Sim installation](docs/isaacsim.md), use `./prometheus --simulator isaacsim --execute` for the configured sequence or [enable heating](docs/workflow.md#operate-the-handle-switch-in-simulation) for all nine tasks. A profile that omits `simulator` uses MuJoCo. The [physical operator guide](docs/real-robot.md) covers the DGX and its separate station calibration.

Watch the handle switch in [Isaac Sim](docs/media/isaacsim-handle-switch.mp4) and [MuJoCo](docs/media/mujoco-handle-switch.mp4). The earlier [Isaac Sim nine-task trial](docs/media/isaacsim-coffee.mp4) and its [measured results](docs/isaacsim.md#recorded-trial) used the old base switch. These tests used offline model responses.

1. Check **SIM**, the live head camera and the measured arm position. Both simulators start at rest. Check that the hands are empty and open and that both arms have room to move.
2. Select **Move to initial pose**. Wait for the measured initial posture. Before starting tasks you can also select **Return to rest pose** to reverse this move. Neither arm button calls Astra.
3. When the console enables **Init tasks**, select it once. This sends images and measured feedback to Astra and authorizes automatic motion after local checks. The controller advances through the enabled rows in order, with no further clicks. Keep the original console tab open, including while **Thinking** and during the [timed waits](docs/workflow.md#heating-and-drainage).
4. Supervise the robot until you select **Stop robot** or press Escape in the focused console and verify the stop. The 50 Hz servo maintains its last targets during planning, between tasks and after completion or a blocked prerequisite. Stopping can release a held object.

Click the live image or its header to [cycle through camera views](docs/workflow.md#camera-views). By default both simulators cycle through head color, head depth and a front view looking at Prometheus. The physical console cycles between color and depth when the D435i supplies both.

Switching to a terminal or resizing the browser does not request a stop. The controller still requests a stop if you close or reload the page, the heartbeat expires, video or telemetry goes stale, or a control fault occurs. A browser that suspends the page or slows its timers can interrupt the heartbeat.

Model calls require an authenticated Codex CLI with access to `gpt-6.3-astra` and consume quota. [CLI discovery](gpt_cli.py) checks PATH and native OpenAI VS Code bundles on Linux x86-64 and ARM64. Check the [operator steps](docs/shared-pickup.md#try-it-on-the-simulator) and [state transitions](docs/workflow.md#state-transitions) before running.

Choose a single command per session for a narrower experiment.

```bash
# Observe only with the shipped default profile.
./prometheus

# Move between arm poses and preview a plan for task 1 without executing it.
./prometheus --only-task 1 --enable-poses

# Lift the mug and hold it until stopped.
./prometheus --only-task 1 --execute --video

# All configured tasks, with optional checks during approach and the raised hold.
./prometheus --execute --guide --review --video
```

`--headless` prints the private URL without launching a browser. The same motion buttons and heartbeat checks apply. The program prints the run directory. With `--video`, the head feed is saved as `head.mp4`. Keep the console URL and station data private.

## Experiment with motion primitives

- **Astra** localizes the rim and proposes a [bounded six-command lift](docs/shared-pickup.md#the-six-command-pickup-profile). It can veto closure with `--guide` and assess four images with `--review`. For tasks 2–9, [run_goal](task_policy.py) supplies the goal, fresh observations, available primitives and numerical examples. Astra chooses whether to act, observe, finish or stop. The controller independently checks each result.
- **The local controller** checks the proposal, solves inverse kinematics on an independent robot and table model, retimes the path, checks the operator lease and monitors contact, posture, tracking and motor health. Its kinematics buffers contain no coffee objects.
- **Robot I/O** supplies calibrated head RGB-D, joint position and velocity, IMU, right hand pressure, stop state and motor temperatures. It accepts bounded joint and gravity targets. Both [simulator adapters](simulators.py) also model [thermal channels](sim_telemetry.py), left-hand feedback and bench instruments such as contact switches, a scale and flow sensors. See the [MuJoCo](sim_appliance.py) and [Isaac Sim](isaac_sensors.py) implementations. Simulation coordinates and offline audit data stay outside the planner.

## Configure a run

[config.yaml](config.yaml) lists defaults, units and existing limits. A named profile replaces the repository file. Omitted fields use built-in defaults. In a partial `tasks` section, omitted tasks are disabled. CLI flags override that selection. Use `--only-task`, `--start-at` or individual switches without changing controllers.

```bash
./prometheus --config config/coffee-assisted.yaml --list-stages
./prometheus --config config/coffee-local.yaml --show-config
./prometheus --only-task 1 --cup .260 -.065 --execute
./prometheus --start-at 2 --list-stages
./prometheus --real_robot true --start-at 2 --list-stages
```

Arm positioning, pickup and later tasks use a tabletop plane estimated from D435i depth and the IMU. The controller rechecks the estimate before task motion. A missing or unreliable estimate blocks planning. The console requires no height entry or confirmation. On hardware, [verify the bench geometry independently](docs/real-robot.md#diagnose-grasp-height-without-motion) before proceeding.

The assisted profile skips the kettle switch. Task 4 still needs measured evidence of heating. Skipping a task cannot supply its result. A [resume file](docs/workflow.md#resume-a-simulation) is a measurement reference. It never restores simulated state, replays targets or authorizes motion.

The minimum waits are 270 seconds for heating in task 4 and 8 seconds for drainage in task 7. Check `limits.process.heat_wait_s` and `limits.process.drain_wait_s` in the active profile. The controller checks support, grip, automatic heater cutoff, flow and spill independently. It requires no numeric water temperature or scale weight for task completion. Motor temperature limits still apply throughout.

The old `pickup`, `pickup-check`, `local`, `head` and `gpt` subcommands have been removed. Use `./prometheus --config FILE` directly. Older files with a `pickup` group are read as `supervision` without changing task selection. Profiles with simulation policies, automatic assistance or demonstration options need those keys removed. Use `--show-config` to check the result.

## Physical G1 and the web console

Review the [DGX procedure](docs/real-robot.md) first. Select physical I/O explicitly on the command line with `--real_robot true`. The alias `--real-robot` and either spelling without a value also select hardware. Check the selected profile for `execute` and `enable-poses` before connecting. For an authorized read-only session, start with the following commands.

```bash
./prometheus --real_robot true --no-execute --no-enable-poses --show-config
./prometheus --real_robot true --no-execute --no-enable-poses
```

Preserve the measured profiles in `config/local/`. Check locally before sharing real images or telemetry with a model. The [supervised trial](docs/real-robot.md#one-supervised-trial) requires exclusive control and an on-site operator with the physical stop in reach. The [shared arm trajectory](docs/shared-pickup.md#arm-positioning) remains unverified on the physical robot. Physical arm positioning requires both hands open and empty, a calibrated D435i and a measured bench. Both `--enable-poses` and `--execute` require local profiles and reject calibration and bench overrides on hardware. The controller holds the measured waist position and keeps joint 20 passive. Never rearm automatically.

## Run from a fresh clone

The robot model, coffee station, 120 mesh and texture files, control code and sample episode are included. MuJoCo and the offline console work without sibling repositories, private model weights or robot services. [Isaac Sim](docs/isaacsim.md) adds a separate Python 3.11 environment and uses the coffee models in the adjacent `UnifoLM-WLA-Prometheus` checkout.

The offline tests and episode verifier run on Ubuntu 26.04 (x86-64) and Ubuntu 24.04 (ARM64, DGX Spark) with Python 3.12. MuJoCo uses EGL for offscreen rendering and GLFW for interactive windows. Install an EGL implementation, OpenGL and the DejaVu fonts. The following example uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/i2ca/prometheus-auto-coffee.git
cd prometheus-auto-coffee
uv venv --python 3.12
uv pip install -r requirements.txt
./prometheus test
./prometheus verify
```

If you already have Python 3.12 with venv, you can use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt` instead of the two uv commands.

## Offline verification

```bash
./prometheus test test_workflow.py test_robot_io.py test_sim_body.py test_sim_telemetry.py
./prometheus test test_primitive_replay.py
./prometheus watch
./prometheus verify
```

The first test group covers the current workflow. The second reproduces the historical simulation using saved Astra replies. `watch` plays archived clips. `verify` checks recorded evidence. Neither command opens a robot session.

## What happened in the recorded five-stage run

The original [five-stage recording](demo/videos/00-sequence.mp4) and [skill guide](docs/skills.md) remain available for comparison. Archive clip numbers below refer to that experiment.

| Skill | Measured result | Recording |
| --- | --- | --- |
| Pick up the mug | The right hand lifted the mug 79.62 mm with three fingers in contact. | [Mug](demo/videos/01-mug.mp4) |
| Place it under the dripper | After release, the center of the mug was 3.30 mm from the filter axis. | [Placement](demo/videos/02-dripper.mp4) |
| Switch on the kettle | The left hand pressed the button 5.63 mm with a peak contact force of 1.14 N. The heater reached automatic cutoff. | [Switch](demo/videos/03-switch.mp4) |
| Pick up the kettle | The left hand wrapped around the handle and lifted the kettle 185.52 mm. The palm and three fingers touched the handle. | [Kettle](demo/videos/04-kettle.mp4) |
| Pour into the dripper | The kettle reached 66.59° of tilt. The stream hit the filter for 5.32 s before the robot returned the kettle upright. | [Pour](demo/videos/05-pour.mp4) |

The liquid model recorded **75.26 mL in the mug** at the end of the run. Of the 123.31 mL poured, 23.05 mL remained in the filter, 20 mL in the grounds and 5 mL in the cloth. The model recorded zero spillage. The [water balance](demo/water.json) and [stage measurements](demo/report.json) contain the underlying values.

### How the hand holds the kettle

In the [stage 4 close-up](demo/videos/04-kettle.mp4), the index and middle fingers curl through the opening. The thumb closes from the opposite side and seats the handle against the palm. The inset highlights the handle in orange and the fingers in blue, then shows the thumb from the other side. These colors are used only in playback. Run `./prometheus watch --stage 4` to inspect the grasp offline.

The [handle check](handle.py) stops the simulation before lifting if any of the three fingers or the palm misses the handle, or if the index and middle fingers fail to pass through the opening. The [grasp guide](docs/skills.md#kettle-handle-grasp) explains the geometric assumptions and how the simulator checks the grip while pouring.

### Reproducibility and hardware scope

The [recorded states](demo/frames.jsonl) span one continuous run. The two-camera videos use MuJoCo framebuffers reconstructed from those states. The verifier compares all 1,038 decoded frames of the five clips against the sequence, checks the observation hashes and validates the sampled torques, timestamps and water balance.

The [local repeat](demo/validation/local-repeat.json) reproduced the same sampled motion. A [second arrangement](demo/validation/shifted.json) also passed all five stages. These are two prepared layouts. The robot has a fixed pelvis, the dripper starts with grounds, the kettle starts with water and the coffee jar stays closed. The results do not demonstrate operation in an unfamiliar kitchen.

The [experiment notes](docs/skills.md#what-to-investigate-before-hardware-trials) identify assumptions that matter for hardware research, including sustained finger torque limits, simplified contact, accelerated heating and flow. The [source notes](docs/sources.md) document the original code, asset provenance and upstream terms.
