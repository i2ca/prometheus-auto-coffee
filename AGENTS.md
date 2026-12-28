# Prometheus Auto Coffee · Codex handoff to the DGX

**Checkpoint 2026-12-28, code revision [63cb011](https://github.com/i2ca/prometheus-auto-coffee/commit/63cb011ab4d67930108fca3978aa871fb7dd24d1).** This is the continuation guide for the workstation connected to the physical Prometheus. Use it when the user asks to resume the DGX work. Reading this file alone authorizes no robot access, image upload or movement.

The next milestone is to **see the live head camera on the DGX, locate one empty mug with GPT-6.3 and verify a stage 1 plan in read-only mode**. Report the results before considering any motion. Use Brazilian Portuguese for this handoff conversation. Keep repository code, tests and documentation in English.

## Where we left off

- The long-term goal is Wozniak’s Coffee Test. See the [original request](docs/initial-prompt.md), [simulation results](README.md) and [skill guide](docs/skills.md). MuJoCo runs all five skills. The kettle grasp now wraps the fingers through its handle. The physical switch differs from the simulation. Stage selection `--stages 1,2,4,5` models a human switching it on in simulation.
- The physical adapter supports **stage 1 only**. The right Dex3 closes around the mug body. GPT identifies the rim in one image. Local code estimates position, plans the arm path and checks contact. There is no continuous GPT tracking or direct model control of the motors.
- On the original x86-64 workstation, 127 offline tests passed and `./prometheus verify` validated the recorded episode. A real GPT call located a synthetic mug through the emulated camera. Separate browser tests used an emulated bridge, synthetic pressure and a recorded detection to exercise the full cycle and early stop. **No physical grasp or DGX installation has been verified.**

## 1. Inspect the DGX and test offline

The three repositories are already cloned under `~/humanoid` and the VS Code Codex extension is set up. Work in `prometheus-auto-coffee`. Check the actual architecture, revisions, local changes and existing environment first.

```bash
cd ~/humanoid/prometheus-auto-coffee
uname -m
git status -sb
git log -1 --oneline
git -C ../UnifoLM-WLA-Prometheus log -1 --oneline
git -C ../prometheus-vla log -1 --oneline
command -v uv
command -v codex
```

The reference checkouts were `UnifoLM-WLA-Prometheus` at `61afdd5` (Jetson services and calibration) and `prometheus-vla` at `4b6e750` (original scene in `psi0/cena/`). See [sources and wikis](docs/sources.md). The coffee repository includes the scene. No WLA model server, training environment or private weights are required.

Use a project-local Python 3.12 environment. Reuse a compatible `.venv`. For a fresh clone with `uv`, run the following, or use the [venv alternative](README.md#run-from-a-fresh-clone).

```bash
test -e .venv || uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
./prometheus test
./prometheus verify
./prometheus gpt --real --stages 1 --list-stages
./prometheus head --dashboard-demo
```

`--list-stages` exits before connecting. The last command stays running with a saved scene and reply. Open the full **Operator console** URL in a browser on the DGX desktop, including the private fragment after `#`. Check **Locate mug** against the [console screenshot](docs/console.png). End the demo with Ctrl+C before reusing the port. Keep the web server on loopback.

If installation fails on ARM64, identify the exact package, Python ABI and wheel availability before changing pins. Keep any compatibility change small and test it on the DGX. Preserve the existing robot environment.

## 2. Check the Codex executable separately

[gpt_cli.py](gpt_cli.py) first searches `PATH`. Its extension fallback at this revision only recognizes Linux x64 bundles. On `aarch64`, check for a native CLI even if the IDE session works.

```bash
.venv/bin/python -c 'from gpt_cli import resolve_codex; print(resolve_codex())'
codex --version
codex login status
```

The last two commands assume the CLI is on `PATH`. If missing, inspect the installed extension for an executable matching the architecture or use the [official CLI setup](https://developers.openai.com/codex/cli/). If adapting discovery, extend [test_codex_cli.py](test_codex_cli.py). Keep credentials private. [Login status](https://developers.openai.com/codex/cli/reference/) checks authentication. To check access to the exact configured model `gpt-6.3-astra` with no lab image, use the following optional call when model use is requested. It consumes quota.

```bash
./prometheus locate --image demo/head/nominal-input.png --only mug
```

## 3. Observe live data without moving the robot

When the user requests live observation, read the [physical operator guide](docs/real-robot.md) and the sibling file `../UnifoLM-WLA-Prometheus/docs/wiki/Robo-G1.md`. Confirm the Jetson address with the local setup. The launcher defaults to `192.168.123.164` and accepts `--robot-host`. Run the coffee client on the DGX. The following command only subscribes to the robot's streams.

```bash
./prometheus gpt --real --stages 1
```

Check **Shadow · Motion off** in the browser. A latched stop can remain latched for observation. Do not use the separate Jetson diagnostic panel's pose or rearm controls to troubleshoot telemetry.

| Observation | Check on the existing setup |
| --- | --- |
| No fresh camera | `cameras_wla_server.py` on 5555, `head_stereo_left`, inverted ZED VGA `largo`, 640 × 480, DGX and Jetson clock synchronization. |
| Camera works, bridge unavailable | `dex3_g1_server_v3_panico.py` publishes body, right Dex3, mode and panic on 6001, 6002, 6004 and 6007. The camera works independently. |
| Crosshair but no metric position | Check fresh telemetry, camera calibration and the measured bench file. **Locate mug** sends one live frame to GPT. Let the operator decide when the view is suitable to share. |

Both server sources are under `../UnifoLM-WLA-Prometheus/lerobot-ext/robo_g1/`. Diagnose missing streams before proposing changes to Jetson services.

## 4. Validate coordinates and reach in Shadow mode

Check for `~/servo_camera.json` and `~/coffee-bench.json` on the DGX. Both were missing on the original workstation. Confirm the calibration matches the installed ZED and its mount. The sibling `lerobot-ext/wla/grava_servo_camera.py` reads `~/mapas/calib_lidar_camera.json` and writes the calibration. Inspect existing files before considering regeneration.

Use the [bench template](docs/bench.example.json) and [measurement definitions](docs/real-robot.md#measure-and-check-a-path-without-motion). Obtain the actual signed table height relative to the pelvis, mug height, outside diameter and a validated Dex3 pressure threshold. Never substitute simulated values. When both files are valid, stop the idle console and restart it with measurements.

```bash
./prometheus gpt --real --stages 1 \
  --calibration ~/servo_camera.json --bench ~/coffee-bench.json
```

Compare the reported center with an independent measurement. X points forward and positive Y points left. Record the difference in millimeters. With a synthetic table at −65 mm, (330, −190) mm failed reach and (270, −140) mm passed planning. These are regression cases only. Preserve the true measurements and rejection checks.

**Report back here.** Summarize the DGX architecture, setup and tests, CLI/model result, camera age, bridge and stop state, missing measurements, estimated versus measured XY and plan result. Separate observed facts from assumptions. Keep URLs with tokens, images, calibration and `runs/` local.

## Before any later physical trial

Remote desktop access cannot provide a local emergency stop. Leave `--execute` off during this handoff. For a separately requested trial, follow the [supervised procedure](docs/real-robot.md#one-supervised-trial) and [Unitree safety guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). A trained person must be at the robot with the physical stop in reach, exclusive control and a clear workspace. Leave the hold control to that operator. A network failure can prevent a software stop.

The plan assumes the team's recording pose, an open right hand and an empty, unbreakable mug with its handle to the robot's left. It holds the waist and left arm, checks opposing finger pressure, requests a 55 mm lift, lowers in place and requests a latched stop. It does not automatically release the mug. A completed command sequence still requires visual confirmation of the grasp.

For future feedback, start with [Station.snapshot](real.py) and [the web UI](web/station.js). The [implementation map](docs/real-robot.md#adding-feedback) identifies the camera, projection, motion, bridge and HTTP modules.
