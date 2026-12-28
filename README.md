# Prometheus Auto Coffee

Prometheus, I2CA’s Unitree G1 with Dex3 hands, makes pour-over coffee at a prepared workstation in MuJoCo. This repository implements five reusable manipulation skills for our research toward **Wozniak’s Coffee Test**. The recorded five-skill run takes 41.54 seconds of simulated time.

[**Watch the full sequence**](demo/videos/00-sequence.mp4) · [Original project request](docs/initial-prompt.md) · [Skill guide](docs/skills.md) · [Sources and wikis](docs/sources.md)

[**Physical G1 – mug trial**](docs/real-robot.md) · [Preview the web console](docs/console.png)

[![Two camera views of Prometheus holding the kettle by its handle and pouring into a dripper above a white mug](demo/cover.png)](demo/videos/00-sequence.mp4)

## What happened in the recorded run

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

Tested on Ubuntu 26.04, x86-64, with Python 3.12. The simulator uses EGL for offscreen rendering and GLFW for interactive windows. Install an EGL implementation, OpenGL and the DejaVu fonts. The following example uses [uv](https://docs.astral.sh/uv/).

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
| `./prometheus head --real --stages 1` | View the physical head camera and telemetry. Click **Locate mug** to send one image to GPT-6.3. Motor commands are disabled. |
| `./prometheus verify runs/EPISODE` | Check a complete new recording. Replace `runs/EPISODE` with the path printed at startup. |

New episodes use separate directories in `runs/`. The launcher leaves [the reference episode](demo/) intact. To compare object placements or use a specific output directory, see [Running experiments](docs/skills.md#running-experiments).

### Physical G1 and the web console

The experimental `--real` flag switches stage 1 to the team's Jetson camera and v3 bridge. Open the full local URL printed by the launcher. The [operator guide](docs/real-robot.md) covers camera setup, measured calibration, read-only planning and the separate `--execute` option for one supervised trial with an empty mug. The code has been tested against emulated hardware. Physical grasp performance is unverified. All five-stage demos and measurements here are simulated.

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

Run `./prometheus gpt --video` from a regular terminal or VS Code. The simulator prints the selected Codex executable at startup. It first checks `PATH`. On Linux x86-64 it can also use the newest executable bundled with the OpenAI extension in `~/.vscode/extensions/`. If neither is available, install the standalone Codex CLI and run `codex login`.

1. [Vision](vision.py) finds circular features by color and shape in a calibrated overhead RGB view. Letters identify targets on the camera panel.
2. [The visual policy](policy.py) asks the model to select one command and target using that panel, the head camera, an external view and a close-up. See the [image before pouring](demo/decisions/07.png), [instructions](demo/decisions/07.txt) and [response](demo/decisions/07.json).
3. [The runner](run.py) enforces the requested order and stops on incompatible choices or failed stage checks. [Motion skills](skills.py) generate the wrist paths. [The controller](engine.py) solves inverse kinematics and applies torque-limited proportional and derivative control. The model selects high-level commands. The controller computes the individual motor commands.
4. [The monitor](monitor.py) uses simulator state to evaluate contacts, heating, alignment and flow. The mug and kettle move through contact with the hands and supports. Both are free bodies throughout the episode.

### Reproducibility and hardware scope

The [recorded states](demo/frames.jsonl) span one continuous run. The two-camera videos use MuJoCo framebuffers reconstructed from those states. The verifier compares all 1,038 decoded frames of the five clips against the sequence, checks the observation hashes and validates the sampled torques, timestamps and water balance.

The [local repeat](demo/validation/local-repeat.json) reproduced the same sampled motion. A [second arrangement](demo/validation/shifted.json) also passed all five stages. These are two prepared layouts. The robot has a fixed pelvis, the dripper starts with grounds, the kettle starts with water and the coffee jar stays closed. The results do not demonstrate operation in an unfamiliar kitchen.

The [experiment notes](docs/skills.md#what-to-investigate-before-hardware-trials) identify assumptions that matter for hardware research, including sustained finger torque limits, simplified contact, accelerated heating and flow. The [source notes](docs/sources.md) document the original code, asset provenance and upstream terms.
