# Prometheus Auto Coffee

Prometheus, I2CA’s Unitree G1 with Dex3 hands, makes pour-over coffee at a prepared workstation in MuJoCo. This repository implements five reusable manipulation skills for our research toward **Wozniak’s Coffee Test**. The recorded five-skill run takes 41.54 seconds of simulated time.

[**Watch the full sequence**](demo/videos/00-sequence.mp4) · [Original project request](docs/initial-prompt.md) · [Skill guide](docs/skills.md) · [Sources and wikis](docs/sources.md)

[**Physical G1 – mug trial**](docs/real-robot.md) · [Preview the web console](docs/console.png)

[![Two camera views of Prometheus holding the kettle by its handle and pouring into a dripper above a white mug](demo/cover.png)](demo/videos/00-sequence.mp4)

## Develop one Astra controller for MuJoCo and Prometheus

Use this workflow for **stage 1**. The same code observes the head RGB-D stream, joints, IMU and hand pressure, asks GPT-6.3 Astra for decisions and drives the right arm and Dex3. The adapter supplies the sensors, calibration and command transport.

```bash
./prometheus pickup --sim --execute --guide --review --video
```

In the web console, select **Plan pickup with GPT-6.3**. At **Ready**, review the plan, tick the confirmation and click **Start simulated pickup** once. Keep the tab focused. Close the session with Ctrl+C in the terminal after the review. The terminal prints the run folder.

The shipped [config.yaml](config.yaml) defaults to simulation and planning only. Choose `--real` explicitly on the DGX. Use `--no-execute` for planning only on either device. Physical presets are also opt-in. The five-stage simulation below uses the original coffee scene and controller. Stages 2–5 have no hardware implementation.

[Shared controller and transfer guide](docs/shared-pickup.md) · [Simulated head video](demo/pickup/head.mp4) · [Four views reviewed by Astra](demo/pickup/review.png)

## Configure a run

The launcher reads [config.yaml](config.yaml) from the repository. It documents each option, including units and device restrictions. Existing installations need PyYAML. Run `uv pip install --python .venv/bin/python -r requirements.txt` once after updating the checkout.

The [simulated pickup profile](config/pickup-sim.yaml) enables guidance, review and video. Use these commands separately.

```bash
# Check settings without opening the camera, contacting the robot or calling Astra.
./prometheus --config config/pickup-sim.yaml --show-config

# Start the same simulated trial as the full pickup command above.
./prometheus --config config/pickup-sim.yaml

# Override just the mug position and recording for one run.
./prometheus pickup --config config/pickup-sim.yaml --cup .310 -.170 --no-video
```

- **Precedence** — command-line arguments override the selected YAML file. A named `--config FILE` replaces the repository file. Missing keys use the built-in defaults. A command on the CLI overrides `command`. Without a command the shipped profile plays the saved video.
- **Names** — use the long option without `--` in YAML. Write `true` or `false` for switches. The CLI supports `--video` and `--no-video`, and `--no-cup` clears a configured position. `--sim` selects `real: false`. `--headless` disables `open-browser` or `window`. Use `--through 2` to replace a configured list of stages.
- **Sections** — `pickup` controls the shared mug controller. `simulation` applies to `local`, `gpt`, `head` and stage previews. `dashboard` covers the real and demo consoles. `monitor` applies to `coffee` and `pickup-check`. Other sections use their command name. `test` passes arguments directly to pytest.
- **Paths** — `--config` can come before or after the command. Relative profile paths start at the caller's directory. Other relative paths start at the repository root. Keep private profiles in the ignored `config/local/` directory. Save a reusable profile with `./prometheus pickup --sim --execute --guide --show-config > my-trial.yaml`. Choose a new filename so shell redirection cannot truncate your input.
- **Device changes** — physical pickup requires `--real` or an explicitly selected file containing `pickup.real: true`. Switching devices clears inherited execution, presets, calibration paths, host and simulated placement. Use `--no-execute` to clear inherited guidance, review and level-table checks. A physical profile still requires measured station files and operator confirmation for motion.

## What happened in the recorded five-stage run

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
| `./prometheus --list-stages` | List stage numbers and assignments without starting the simulator or calling a model. |
| `./prometheus head --stages 1,2,4,5 --video` | Let a simulated human turn on the kettle after mug placement. Add `--wait-for-human` to wait for Enter. |
| `./prometheus watch` | Play the saved videos. Space pauses, 1–5 select a clip, 0 returns to the sequence and Esc closes the player. |
| `./prometheus local` | Run the five skills in a 3D window using local vision and a fixed command order. |
| `./prometheus local --through 2` | Stop after placing the mug under the dripper. |
| `./prometheus local --headless --video` | Run and record a new episode without opening a window. |
| `./prometheus gpt --video` | Ask GPT-6.3 Astra for visual decisions and record a new episode. |
| `./prometheus locate` | Find five landmarks in a head image using GPT-6.3 and check errors against the simulated scene. |
| `./prometheus head --video` | Run the fixed skill sequence using only the head camera for GPT localization and record the result. |
| `./prometheus head --dashboard-demo` | Try the web console offline with a recorded camera image and GPT response. |
| `./prometheus head --dashboard-gpt --open-browser` | Let GPT-6.3 choose actions from MuJoCo images in the web console. No physical robot connection. |
| `./prometheus configure` | Create a private bench template in `config/local/` offline. Keep existing measurements. |
| `./prometheus dex3` | Record unloaded pressure noise from the right hand. See [Dex3 measurements](docs/real-robot.md#right-dex3-contact-measurements). No motion or configuration changes. |
| `./prometheus head --real --stages 1` | View the physical head camera and telemetry. **Locate mug** and **Inspect scene** each send one image to GPT-6.3. Motor commands are disabled. |
| `./prometheus verify runs/EPISODE` | Check a complete new recording. Replace `runs/EPISODE` with the path printed at startup. |

New episodes use separate directories in `runs/`. The launcher leaves [the reference episode](demo/) intact. To compare object placements or use a specific output directory, see [Running experiments](docs/skills.md#running-experiments).

### Physical G1 and the web console

Run the console on the DGX and open the full private URL printed by the launcher. In **Shadow** it reads existing [Jetson services](docs/real-robot.md#required-jetson-services) over ZMQ and HTTP. A camera alone supports pixel localization. Path checks also need fresh bridge telemetry, a matching camera profile and measured bench data.

To try the five **Coffee tasks** with the robot switched off, run `./prometheus head --dashboard-demo --open-browser`. Select a task to see its recorded example. **Simulate** runs a fresh local MuJoCo episode through that task, including preceding stages. The result appears below the video. In Demo and Shadow these tests use no GPT calls or motor commands. **Go to mug controls** returns to the separate stage 1 workflow. Stages 2–5 are simulation only.

In **GPT-6.3 · MuJoCo**, select **01 Pick up the mug** and press **Run stage 1** to test only the mug. The simulation pauses for two visual decisions, first to reach and then to lift. **Awaiting GPT** shows the time spent waiting for the current decision. During movement the clock shows simulated time. The dashboard targets real-time playback at 25 frames per second and never fast-forwards through a model delay. Each run uses model quota. **Stop simulation** cancels the run.

**Robot feedback** shows the peak motor average and separate casing and winding readings. The [application interlock](docs/real-robot.md#motor-temperatures) requires casing temperatures below 75 °C and winding temperatures below 90 °C for the upper body. The display warns at 60 °C casing. The cutoffs are in [real_thermal.py](real_thermal.py). Check both channels in Shadow after any change.

The [operator guide](docs/real-robot.md) covers [private station files](docs/real-robot.md#private-station-files), the bundled [nominal D435i mount](config/g1-d435i-mount.urdf) for Shadow and the separate supervised D435i trial. Keep measurements, calibration and captures local. The integrated physical pickup has not been tested end to end. All five-stage demos and measurements here are simulated.

#### Real mug pickup workflow

Run `./prometheus pickup --real` to open a real, read-only stage 1 session. **Locate mug** works at rest. In Shadow, the D435i estimates the tabletop plane from each depth capture and computes the local table height relative to the pelvis at the mug. The rim adds the measured mug height. See [height diagnostics](docs/real-robot.md#diagnose-grasp-height-without-motion) for the IMU comparison. The experimental `./prometheus pickup --real --execute --level-table` session uses this correction with an independent vertical height check. Omitting `--level-table` during execution selects the fixed bench profile.

**Plan pickup with GPT-6.3** requires the measured right arm in the team's initial pose with the right hand open. It obtains a new image for localization. After a valid metric fit, it sends the same image again along with the measured rim, right arm, right Dex3, waist and IMU data. Astra can request a new observation, choose a normal or slower reach and conditional lift, or stop. See [optional in-motion guidance and post-trial review](docs/shared-pickup.md#what-astra-decides). Local code checks fresh sensor readings, computes the path from the measured joints and verifies it again. No model output supplies motor targets. Planning never sends actuator commands.

**Base tilt / limit** shows the larger absolute value of IMU roll and pitch. The starting pose check allows up to 0.075 rad per axis, set by `BASE_TILT_LIMIT_RAD` in [real_motion.py](real_motion.py). A successful pose check lets the operator request planning. The D435i preview accepts an XY difference of up to 15 mm between RGB and depth centers in one capture, set by `RGB_DEPTH_LIMIT_MM` in [real.py](real.py). The separate limit for rim movement between captures remains 4 mm.

Run `./prometheus pickup --real --enable-poses` for **Real poses · Pickup planning only**. The console opens without moving the robot. A local operator can request **Move to initial pose** from measured rest or **Return to rest pose** from the measured initial pose. Both presets move **both arms, both hands and the waist**. Check the [operator procedure](docs/real-robot.md#initial-pose-on-prometheus) before confirming either preset.

For [one supervised physical trial](docs/real-robot.md#one-supervised-trial), run `./prometheus pickup --real --execute`. The same console offers **Move to initial pose** from rest and **Return to rest pose** from initial before the trial. After a preset, follow the local bridge recovery procedure and verify the initial pose before planning. The operator must have exclusive control, a clear workspace and the hardware stop within reach. Launching the console sends no motion command. Select **Plan pickup with GPT-6.3** to compute a fresh plan. Review the result, confirm locally and click **Start pickup** once. Only the right hand attempts the grasp. The controller supports the measured left arm posture with joint 20 passive. No saved preview can start a trial. The console never rearms the bridge.

#### Coffee console

```bash
./prometheus coffee
```

The console opens on a free loopback port. **Move to initial pose** and **Return to rest pose** show the two directions of the simulated right arm transition. Each numbered task runs a fresh local MuJoCo episode through the selected stage. The simulated kettle skills use the left hand. **Stop simulation** or Escape cancels the current simulation. The real camera and feedback remain read-only in their own panel. Neither the simulation nor its stop button controls Prometheus. The seven simulation buttons use no GPT quota. **Locate mug** and **Inspect scene** send a real image to GPT when selected.

#### Connect to Prometheus

The team's Jetson launcher is `~/Script_Prometheus_int/init_prometheus-vla.sh` on `ssh unitree@192.168.123.164`. It starts cameras, diagnostics on port 8095 and the v3 bridge. It can change control mode and issue motor commands. Leave it running if the local operator has already started it. For [camera-only operation](docs/real-robot.md#if-the-console-is-waiting-for-the-head-camera), the bridge can remain off.

Open the read-only console from a terminal on the DGX. The shortcut selects an available loopback port and accepts no motion flags.

```bash
cd ~/humanoid/prometheus-auto-coffee
./prometheus pickup-check
```

Check **Shadow · Motion off** and **Live**. **Locate mug** sends one frame to GPT-6.3. The page shows the wait time, keeps the head feed live and offers the selected still below the camera. With telemetry, a matching camera profile and bench geometry, the rim coordinates are X forward, Y left and Z up in millimeters from the pelvis. Z comes from table height plus mug height. A nominal URDF mount gives an estimate that needs independent verification.

With fresh telemetry and a calibrated D435i, the yellow outline shows the allowed rim center region in the live image. It does not account for obstacles or guarantee reach. The overlay is drawn by the browser and stays out of the image sent to GPT.

Check **Robot feedback → Starting pose**. **Shadow OK** means the posture passes the initial checks. **Check pose** lists the issues. Shadow starts with measured joint positions and plans only the right arm and right Dex3. No recording pose is required. **Right-hand path checked** confirms the model checks only. The physical robot receives no motion commands.

#### Adjust the physical station

- **Right Dex3.** The operator confirmed a contact threshold of 1.922 kPa for lifting this empty mug. The active value belongs in `contact_kpa` in `config/local/bench.json`. Keep the validation record in `config/local/dex3-contact.json`. For an unvalidated candidate, leave `contact_kpa` null and use `shadow_contact_kpa` for previews only.
- **Calibrated D435i.** The DGX reads the private `config/local/head-d435i.json` by default. Preserve it when it contains a measured pose. Importing the URDF with `--replace` overwrites that pose. See the [coordinate convention and verification procedure](docs/real-robot.md#d435i-head-mount-in-shadow).
- **Camera.** The nominal head mount in [config/g1-d435i-mount.urdf](config/g1-d435i-mount.urdf) places the D435 link 57.62 mm forward, 17.53 mm left and 429.87 mm above the torso origin, pitched 47.6° down. To adjust it, copy the file into `config/local/`, edit `xyz` in meters and `rpy` in radians, then [import that copy](docs/real-robot.md#d435i-head-mount-in-shadow). The active profiles are `config/local/head-d435i.json` and `config/local/head-zed.json`. Verify nominal XY independently.
- **Table and mug.** The application reads `config/local/bench.json`. Enter the signed height of the tabletop relative to the pelvis origin in meters, positive upward. The corrected measurement of 58 mm above the pelvis gives `table_z_m = 0.058`. An 83 mm mug then places the rim at Z = +141 mm. Keep measurement notes in `config/local/bench-measurements.json`. The earlier floor estimate is superseded. Leave `contact_kpa` null until validated for this hand. Restart the idle console after bench changes.
- **Measured 70 mm mug.** For the operator's 83 mm tall mug, use `mug_diameter_m = 0.070` and `mug_height_m = 0.083`. The right-hand approach uses the measured rim and adjusts the wrist offset for the change in radius. The recorded simulation retains its original 80 mm mug. See the [vision thresholds and diagnostics](docs/real-robot.md#measure-and-check-a-path-without-motion).

### Choose who turns on the kettle

```bash
./prometheus --list-stages --stages 1,2,4,5
./prometheus local --stages 1,2,4,5
./prometheus head --stages 1,2,4,5 --wait-for-human --video
```

The default is still all five robot stages. With this selection the robot skips the switch. After it places and releases the mug, the simulator supplies a human start signal and waits for automatic heater cutoff before the robot lifts the kettle. This lets the experiment proceed without locating the real kettle's switch. No physical device is connected. See [stage selection](docs/skills.md#stage-selection) for the report and recording format.

### Head-camera localization

Use the [head-camera guide](docs/head-vision.md) to test `vision.locate_gpt()`, inspect an existing photograph without moving the robot, or compare the results with simulated positions. The `head` mode sends five unmarked head-camera images to GPT-6.3 Astra when the robot performs all five stages, or four with human assistance. The control code estimates bench coordinates from the returned pixels, camera calibration and utensil dimensions. The real kettle has a handle-mounted switch. The simulation still uses a switch on its base. See the [annotated frame](demo/head/nominal.png) and [head-mode simulation with assisted heating](demo/head/sequence.mp4).

### How GPT controls the reference simulation

The reference episode uses the **Codex CLI** with an authenticated account that can access `gpt-6.3-astra`. The optional GPT mode makes eight calls, uses account quota and sends simulated camera panels, task instructions and the completed command history to the model. Inference pauses the simulation clock. The local mode and video playback work offline.

Run `./prometheus gpt --video` from a regular terminal or VS Code. The simulator prints the selected Codex executable at startup. It first checks `PATH`. On Linux x86-64 and ARM64 it can also use the newest native executable bundled with the OpenAI extension in `~/.vscode/extensions/`. If neither is available, install the standalone Codex CLI and run `codex login`.

1. [Vision](vision.py) finds circular features by color and shape in a calibrated overhead RGB view. Letters identify targets on the camera panel.
2. [The visual policy](policy.py) asks the model to select one command and target using that panel, the head camera, an external view and a close-up. See the [image before pouring](demo/decisions/07.png), [instructions](demo/decisions/07.txt) and [response](demo/decisions/07.json).
3. [The runner](run.py) enforces the requested order and stops on incompatible choices or failed stage checks. [Motion skills](skills.py) generate the wrist paths. [The controller](engine.py) solves inverse kinematics and applies torque-limited proportional and derivative control. The model selects high-level commands. The controller computes the individual motor commands.
4. [The monitor](monitor.py) uses simulator state to evaluate contacts, heating, alignment and flow. The mug and kettle move through contact with the hands and supports. Both are free bodies throughout the episode.

### Reproducibility and hardware scope

The [recorded states](demo/frames.jsonl) span one continuous run. The two-camera videos use MuJoCo framebuffers reconstructed from those states. The verifier compares all 1,038 decoded frames of the five clips against the sequence, checks the observation hashes and validates the sampled torques, timestamps and water balance.

The [local repeat](demo/validation/local-repeat.json) reproduced the same sampled motion. A [second arrangement](demo/validation/shifted.json) also passed all five stages. These are two prepared layouts. The robot has a fixed pelvis, the dripper starts with grounds, the kettle starts with water and the coffee jar stays closed. The results do not demonstrate operation in an unfamiliar kitchen.

The [experiment notes](docs/skills.md#what-to-investigate-before-hardware-trials) identify assumptions that matter for hardware research, including sustained finger torque limits, simplified contact, accelerated heating and flow. The [source notes](docs/sources.md) document the original code, asset provenance and upstream terms.
