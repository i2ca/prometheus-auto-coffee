# Prometheus Auto Coffee

Prometheus, I2CA’s Unitree G1 with Dex3 hands, makes pour-over coffee at a prepared workstation in MuJoCo. The [nine-task workflow](docs/workflow.md) runs from picking up the empty mug through serving the coffee. It supports individual tasks, skipped steps and restarts from a measured state. This is a research step toward **Wozniak’s Coffee Test**.

[**Motion primitive reference**](docs/primitives.md) · [LaTeX table](docs/primitives.tex) · [Astra commands and results](demo/primitives/coffee.json) · [Earlier nine-task video](demo/workflow/head.mp4) · [Original request](docs/initial-prompt.md) · [Sources and wikis](docs/sources.md)

[![Two camera views of Prometheus holding the kettle by its handle and pouring into a dripper above a white mug](demo/cover.png)](demo/workflow/head.mp4)

## Experiment with motion primitives

GPT-6.3 Astra receives a head image, proprioception, sensor feedback and the device's available operations. It can propose short batches of numerical wrist and finger commands, inspect the outcome and adjust the next batch. The [local controller](motion_control.py) validates and interprets `pose`, `shift`, `hand`, `pivot`, `hold` and `wait_until`. The adapter supplies the available subset. The physical station uses a constrained pickup plan.

Edit the [Astra prompts](prompts/README.md) in `prompts/`. The nine tasks share [one motion planner prompt](prompts/plan_motion_primitives.txt). The supervised RGB-D station has its own [mug pickup prompt](prompts/plan_mug_pickup.txt).

```bash
# Inspect capabilities without initializing a device or requesting inference.
./prometheus --list-primitives
./prometheus --real_robot true --list-primitives

# Plan a simulated pickup from calibration and feedback, without example commands.
./prometheus --sim --execute --headless --policy astra --only-task 1 --no-examples --cup .315 -.175

# Try a different goal with only shift and hold available. Synthetic observations only.
.venv/bin/python wrist_experiment.py --astra
```

The [research notes](docs/primitives.md#recorded-trials) compare a guided coffee run with two smaller experiments without demonstration sequences. The [simulator registry](simulators.py) currently includes MuJoCo. The adapter guide describes the work needed to add Isaac Sim.

## Try the nine tasks

After [installation](#run-from-a-fresh-clone), use the following commands separately.

```bash
# Inspect all tasks, their order and the required starting state.
./prometheus --list-stages

# Run the complete simulation offline, with head video and checkpoints.
./prometheus --config config/coffee-local.yaml

# Run the simulation with GPT-6.3 Astra and the web console.
./prometheus --execute --video

# Test only task 2, starting with the mug already raised in the right hand.
./prometheus --only-task 2 --resume demo/workflow/checkpoints/01-pick_up_mug.json \
  --policy local --execute --headless
```

In the console, check the scene and selected tasks, then confirm and click **Start simulation**. Each task checks its entry condition and result. **Task 1 ends with the mug raised.** Task 2 places it under the filter. The sequence then switches on the kettle, waits for boiling, lifts the kettle, pours, returns the kettle to its base, lifts the filled mug and serves it.

The [Astra primitive run](demo/primitives/coffee.json) passed all nine checks in 63.01 simulated seconds. The mug received 99.95 mL with zero modeled spill. All 71 numerical commands matched the supplied demonstrations. Astra split placement into two batches. The linked video and bundled workflow checkpoints are from an earlier experiment. The [workflow guide](docs/workflow.md) explains how to resume from each checkpoint, assign the switch to a human and interpret the measurements.

**Hardware scope.** The [physical operator guide](docs/real-robot.md) covers the DGX and real Prometheus. The physical controller supports one supervised empty-mug pickup. Tasks 2–9 currently record operator-confirmed external observations on the real robot. Autonomous control for those tasks is available in MuJoCo only.

## Develop one Astra controller for MuJoCo and Prometheus

Use the dedicated RGB-D station to develop and calibrate **task 1**. The same code observes the head RGB-D stream, joints, IMU and hand pressure, asks GPT-6.3 Astra for decisions and drives the right arm and Dex3. The adapter supplies the sensors, calibration and command transport.

```bash
./prometheus pickup --sim --execute --guide --review --video
```

In the web console, select **Plan pickup with GPT-6.3**. At **Ready**, review the plan, tick the confirmation and click **Start simulated pickup** once. Keep the tab focused. Close the session with Ctrl+C in the terminal after the review. The terminal prints the run folder.

The final target holds the mug raised with the fingers closed. The controller sends no command to lower or release it. In the [simulated primitive trial](demo/primitives/pickup.json) the final lift was 48.77 mm. After the bounded hold the station latches a stop. Physical grip may weaken, so the operator must verify the actual result.

[Shared controller and transfer guide](docs/shared-pickup.md) · [Simulated pickup video](demo/primitives/pickup.mp4) · [Astra review frames](demo/primitives/pickup-review.png)

## Configure a run

The launcher reads [config.yaml](config.yaml) from the repository. Every option has an English comment. The default device is MuJoCo, with all nine tasks enabled and execution disabled. `./prometheus` opens a preview. Select a tool such as `pickup` or `watch` explicitly on the command line.

```bash
# Review the same settings on either device without opening a connection.
./prometheus --show-config
./prometheus --real_robot true --show-config
./prometheus --real_robot true --start-at 2 --list-stages

# Skip the physical switch action in the simulation and supply a human start event.
./prometheus --config config/coffee-assisted.yaml --policy local --headless

# Supervised RGB-D trial with guidance, review and video.
./prometheus pickup --config config/pickup-sim.yaml
```

- **Task selection.** Use the YAML `tasks` map. An omitted section selects all nine tasks. In a partial map only entries set to `true` run. The execution order is fixed. Use `--only-task`, `--start-at` and `--resume` for [individual experiments](docs/workflow.md#resume-a-simulation).
- **Precedence.** CLI flags override the selected YAML file. A named `--config FILE` replaces the repository file. Missing values use built-in defaults. `--no-video` turns off a configured recording and `--headless` suppresses browser launch. Use `./prometheus coffee --help` for all task switches.
- **Pickup limits.** The [limits section](docs/real-robot.md#configure-pickup-limits) groups the existing checks by purpose. Override individual YAML fields in the selected profile and restart the station. Use `./prometheus pickup --real_robot true --show-config` to inspect the resolved values offline.
- **Migration.** Move shared options such as `video`, `open-browser`, `robot-host` and `execute` to the top level. Replace `pickup.real` with `real_robot`. Remove `command`, `through` and `stages` from YAML. The former five-stage numbers differ from the nine task IDs. Copy the new default file when migrating an old profile.
- **Paths.** A relative profile path starts at the caller's directory. Other relative paths start at the repository root. Keep private files in the ignored `config/local/` directory. Existing installations need PyYAML. Update with `uv pip install --python .venv/bin/python -r requirements.txt`.
- **Device.** Select Prometheus explicitly with `--real_robot true` on the CLI for the whole run. The profile's execution setting still applies. Use `--no-execute` to disable pickup execution. `--enable-poses` opens a separate supervised physical preparation session. Read the [operator guide](docs/real-robot.md) before connecting.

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

## Run from a fresh clone

The robot model, coffee station, 120 mesh and texture files, control code and sample episode are included. The simulation and offline console work without sibling repositories, private model weights or robot services.

The offline tests and episode verifier run on Ubuntu 26.04 (x86-64) and Ubuntu 24.04 (ARM64, DGX Spark) with Python 3.12. The simulator uses EGL for offscreen rendering and GLFW for interactive windows. Install an EGL implementation, OpenGL and the DejaVu fonts. The following example uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/i2ca/prometheus-auto-coffee.git
cd prometheus-auto-coffee
uv venv --python 3.12
uv pip install -r requirements.txt
./prometheus test
./prometheus verify
```

If you already have Python 3.12 with venv, you can use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt` instead of the two uv commands.

| Command | What it does |
| --- | --- |
| `./prometheus local` | Open the workflow console with offline simulation enabled. |
| `./prometheus gpt --video` | Request Astra decisions and record the simulated head feed. |
| `./prometheus --execute --headless --only-task 1 --policy local` | Run just the full-scene empty-mug lift and save its checkpoint. |
| `./prometheus locate` | Find landmarks using Astra and compare against the simulated fixture. |
| `./prometheus watch` | Play the five-stage archive. Space pauses, 1–5 select a clip, 0 returns to the sequence and Esc closes the player. |
| `./prometheus head --through 5 --video` | Reproduce the archived head-camera experiment. |
| `./prometheus head --dashboard-demo --open-browser` | Try the original pickup console with a recorded image and model reply. |
| `./prometheus configure` | Prepare a private bench template under `config/local/` offline. |
| `./prometheus verify runs/EPISODE` | Verify a complete recording in the archived five-stage format. |

New runs use separate directories under `runs/`. The launcher leaves the [reference recordings](demo/) intact.

### Physical G1 and the web console

Run the console on the DGX and open the full private URL printed by the launcher. In **Shadow** it reads existing [Jetson services](docs/real-robot.md#required-jetson-services) over ZMQ and HTTP. A camera alone supports pixel localization. Path checks also need fresh bridge telemetry, a matching camera profile and measured bench data.

The [nine-task console](docs/workflow.md#one-device-per-run) uses a single selected device. After a supervised physical pickup in a multi-task session, a confirmed stop and measured reference allow the launcher to close the pickup station and open a separate read-only observation console. Use the new URL printed in the terminal. There is no automatic rearm.

**Robot feedback** shows the peak motor average and separate casing and winding readings. The [application interlock](docs/real-robot.md#motor-temperatures) requires casing temperatures below 75 °C and winding temperatures below 90 °C for the upper body. The display warns at 60 °C casing. These defaults are in `limits.thermal` in [config.yaml](config.yaml). Check both channels in Shadow after any change.

The [operator guide](docs/real-robot.md) covers [private station files](docs/real-robot.md#private-station-files), the bundled [nominal D435i mount](config/g1-d435i-mount.urdf) for Shadow and the separate supervised D435i trial. Keep measurements, calibration and captures local. The integrated physical pickup has not been tested end to end. All five-stage demos and measurements here are simulated.

#### Real mug pickup workflow

Run `./prometheus pickup --real_robot true` to open a real, read-only stage 1 session. **Locate mug** works at rest. In Shadow, the D435i estimates the tabletop plane from each depth capture and computes the local table height relative to the pelvis at the mug. The rim adds the measured mug height. See [height diagnostics](docs/real-robot.md#diagnose-grasp-height-without-motion) for the IMU comparison. The experimental `./prometheus pickup --real_robot true --execute --level-table` session uses this correction with an independent vertical height check. Omitting `--level-table` during execution selects the fixed bench profile.

**Plan pickup with GPT-6.3** requires the measured right arm in the team's initial pose with the right hand open. It obtains a new image for localization. After a valid metric fit, it sends the same image again along with the measured rim, right arm, right Dex3, waist and IMU data. Astra can request a new observation, propose six constrained numerical primitives with independent approach timings, or stop. See [optional in-motion guidance and post-trial review](docs/shared-pickup.md#what-astra-decides). Local code checks fresh sensor readings, computes the path from the measured joints and verifies it again. The local controller computes the joint trajectories and motor commands. Planning never sends actuator commands.

**Base tilt / limit** shows the larger absolute value of IMU roll and pitch. The default `limits.posture.base_tilt_rad` allows up to 0.075 rad per axis. A successful pose check lets the operator request planning. The D435i compares RGB and depth centers in one capture using `limits.station.rgb_depth_delta_mm` (default 15 mm). The separate `limits.station.rim_drift_mm` checks rim movement between captures (default 4 mm).

Run `./prometheus pickup --real_robot true --enable-poses` for **Real poses · Pickup planning only**. The console opens without moving the robot. A local operator can request **Move to initial pose** from measured rest or **Return to rest pose** from the measured initial pose. Both presets move **both arms, both hands and the waist**. Check the [operator procedure](docs/real-robot.md#initial-pose-on-prometheus) before confirming either preset.

For [one supervised physical trial](docs/real-robot.md#one-supervised-trial), run `./prometheus pickup --real_robot true --execute`. The same console offers **Move to initial pose** from rest and **Return to rest pose** from initial before the trial. After a preset, follow the local bridge recovery procedure and verify the initial pose before planning. The operator must have exclusive control, a clear workspace and the hardware stop within reach. Launching the console sends no motion command. Select **Plan pickup with GPT-6.3** to compute a fresh plan. Review the result, confirm locally and click **Start pickup** once. Only the right hand attempts the grasp. The controller supports the measured left arm posture with joint 20 passive. No saved preview can start a trial. The console never rearms the bridge.

#### Resume at a later physical task

Use `./prometheus --real_robot true --start-at 2 --list-stages` to preview the remaining tasks without connecting. Read [Observe task boundaries](docs/real-robot.md#observe-task-boundaries) before connecting. A physical checkpoint provides a reference for current measurements. The operator must still verify the posture, grasp and scene locally.

#### Connect to Prometheus

The team's Jetson launcher is `~/Script_Prometheus_int/init_prometheus-vla.sh` on `ssh unitree@192.168.123.164`. It starts cameras, diagnostics on port 8095 and the v3 bridge. It can change control mode and issue motor commands. Leave it running if the local operator has already started it. For [camera-only operation](docs/real-robot.md#if-the-console-is-waiting-for-the-head-camera), the bridge can remain off.

Open the read-only console from a terminal on the DGX. The shortcut selects an available loopback port and accepts no motion flags.

```bash
cd ~/humanoid/prometheus-auto-coffee
./prometheus pickup-check --real_robot true
```

Check **Shadow · Motion off** and **Live**. **Locate mug** sends one frame to GPT-6.3. The page shows the wait time, keeps the head feed live and offers the selected still below the camera. With telemetry, a matching camera profile and bench geometry, the rim coordinates are X forward, Y left and Z up in millimeters from the pelvis. Z comes from table height plus mug height. A nominal URDF mount gives an estimate that needs independent verification.

With fresh telemetry and a calibrated D435i, the yellow outline shows the allowed rim center region in the live image. It does not account for obstacles or guarantee reach. The overlay is drawn by the browser and stays out of the image sent to GPT.

Check **Robot feedback → Starting pose**. **Shadow OK** means the posture passes the initial checks. **Check pose** lists the issues. Shadow starts with measured joint positions and plans only the right arm and right Dex3. No recording pose is required. **Right-hand path checked** confirms the model checks only. The physical robot receives no motion commands.

#### Adjust the physical station

- **Right Dex3.** The operator confirmed a contact threshold of 1.922 kPa for lifting this empty mug. The active value belongs in `contact_kpa` in `config/local/bench.json`. Keep the validation record in `config/local/dex3-contact.json`. The physical trial checks both files against `limits.contact.validated_kpa`. For an unvalidated candidate, leave `contact_kpa` null and use `shadow_contact_kpa` for previews only.
- **Calibrated D435i.** The DGX reads the private `config/local/head-d435i.json` by default. Preserve it when it contains a measured pose. Importing the URDF with `--replace` overwrites that pose. See the [coordinate convention and verification procedure](docs/real-robot.md#d435i-head-mount-in-shadow).
- **Camera.** The nominal head mount in [config/g1-d435i-mount.urdf](config/g1-d435i-mount.urdf) places the D435 link 57.62 mm forward, 17.53 mm left and 429.87 mm above the torso origin, pitched 47.6° down. To adjust it, copy the file into `config/local/`, edit `xyz` in meters and `rpy` in radians, then [import that copy](docs/real-robot.md#d435i-head-mount-in-shadow). The active profiles are `config/local/head-d435i.json` and `config/local/head-zed.json`. Verify nominal XY independently.
- **Table and mug.** The application reads `config/local/bench.json`. Enter the signed height of the tabletop relative to the pelvis origin in meters, positive upward. The corrected measurement of 58 mm above the pelvis gives `table_z_m = 0.058`. An 83 mm mug then places the rim at Z = +141 mm. Keep measurement notes in `config/local/bench-measurements.json`. The earlier floor estimate is superseded. Leave `contact_kpa` null until validated for this hand. Restart the idle console after bench changes.
- **Measured 70 mm mug.** For the operator's 83 mm tall mug, use `mug_diameter_m = 0.070` and `mug_height_m = 0.083`. The right-hand approach uses the measured rim and adjusts the wrist offset for the change in radius. The recorded simulation retains its original 80 mm mug. See the [vision thresholds and diagnostics](docs/real-robot.md#measure-and-check-a-path-without-motion).

### Choose who turns on the kettle

Use `./prometheus --execute --no-turn-on-kettle --human-kettle` in MuJoCo. The [assisted profile](config/coffee-assisted.yaml) stores that selection. The simulated operator turns on the kettle after placement. Task 4 waits for cutoff. With the physical adapter, the local operator verifies the actual switch and heater state.

### Head-camera localization

Use the [head-camera guide](docs/head-vision.md) to test `vision.locate_gpt()`, inspect an existing photograph without moving the robot, or compare the results with simulated positions. The archived `head --through 5` mode sends five unmarked head-camera images to GPT-6.3 Astra when the robot performs all five stages, or four with human assistance. The control code estimates bench coordinates from the returned pixels, camera calibration and utensil dimensions. The real kettle has a handle-mounted switch. The simulation still uses a switch on its base. See the [annotated frame](demo/head/nominal.png) and [head-mode simulation with assisted heating](demo/head/sequence.mp4).

### How GPT controls the five-stage archive

The reference episode uses the **Codex CLI** with an authenticated account that can access `gpt-6.3-astra`. The optional GPT mode makes eight calls, uses account quota and sends simulated camera panels, task instructions and the completed command history to the model. Inference pauses the simulation clock. The local mode and video playback work offline.

Run `./prometheus gpt --through 5 --video` from a regular terminal or VS Code. The simulator prints the selected Codex executable at startup. It first checks `PATH`. On Linux x86-64 and ARM64 it can also use the newest native executable bundled with the OpenAI extension in `~/.vscode/extensions/`. If neither is available, install the standalone Codex CLI and run `codex login`.

1. [Vision](vision.py) finds circular features by color and shape in a calibrated overhead RGB view. Letters identify targets on the camera panel.
2. [The visual policy](policy.py) asks the model to select one command and target using that panel, the head camera, an external view and a close-up. See the [image before pouring](demo/decisions/07.png), [instructions](demo/decisions/07.txt) and [response](demo/decisions/07.json).
3. [The runner](run.py) enforces the requested order and stops on incompatible choices or failed stage checks. [Motion skills](skills.py) generate the wrist paths. [The controller](engine.py) solves inverse kinematics and applies torque-limited proportional and derivative control. The model selects high-level commands. The controller computes the individual motor commands.
4. [The monitor](monitor.py) uses simulator state to evaluate contacts, heating, alignment and flow. The mug and kettle move through contact with the hands and supports. Both are free bodies throughout the episode.

### Reproducibility and hardware scope

The [recorded states](demo/frames.jsonl) span one continuous run. The two-camera videos use MuJoCo framebuffers reconstructed from those states. The verifier compares all 1,038 decoded frames of the five clips against the sequence, checks the observation hashes and validates the sampled torques, timestamps and water balance.

The [local repeat](demo/validation/local-repeat.json) reproduced the same sampled motion. A [second arrangement](demo/validation/shifted.json) also passed all five stages. These are two prepared layouts. The robot has a fixed pelvis, the dripper starts with grounds, the kettle starts with water and the coffee jar stays closed. The results do not demonstrate operation in an unfamiliar kitchen.

The [experiment notes](docs/skills.md#what-to-investigate-before-hardware-trials) identify assumptions that matter for hardware research, including sustained finger torque limits, simplified contact, accelerated heating and flow. The [source notes](docs/sources.md) document the original code, asset provenance and upstream terms.
