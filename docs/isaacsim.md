# Isaac Sim for the coffee station

[Workflow](workflow.md) · [Configuration](../config.yaml) · [Shared controller](shared-pickup.md) · [Asset sources](sources.md#current-io-adapters)

Isaac Sim is an optional Linux x86-64 simulator for the same operator console, Astra prompts, motion primitives and local controller. The checked-in profile selects Isaac Sim. A profile that omits `simulator` uses MuJoCo. Neither simulator connects to Prometheus.

## Recorded trial

The current handle switch is shown in the [Isaac Sim head view](media/isaacsim-handle-switch.mp4) and [MuJoCo side view](media/mujoco-handle-switch.mp4). Both tests used offline decisions. The earlier trial below used the base-mounted button.

The [two-minute recording](media/isaacsim-coffee.mp4) shows the head camera during one continuous nine-task trial on 29 December 2026. Playback is at 2× speed, with the boiling wait at 32×. The test supplied offline model responses. All motions, thermal updates, contacts, camera exposures and verification checks ran in the simulator and shared controller. No task reset the scene or stopped the servo.

| Measurement | Result in this run |
| --- | --- |
| Physical time in the simulation | 480 s in 480.0 s of wall time at the last periodic sample |
| Empty mug after release | 1.39 mm estimated radial offset from the filter axis, within the 5 mm margin |
| Kettle on the base | Physical button contact, heating and automatic cutoff at 100 °C |
| Kettle lifted by the right hand | 6.65 N on the palm and 14.99 N on the fingers at verification |
| After pouring and returning the kettle | Base contact restored, handle released, filter drained |
| Mug after serving | Upright on the service surface, 105.13 mL received, 0 mL spilled in the liquid model |

The final hold continued until the test requested Stop and received confirmation. A separate test moved both arms from rest to initial and back with the front camera disabled. These trials establish feasibility on the default scene. They do not measure success rates, live model performance or transfer to hardware.

## Install once

Complete the [regular setup](../README.md#run-from-a-fresh-clone) first. Keep the Python 3.12 environment for the application and its independent kinematics model. The [installer](../install_isaacsim.sh) uses `uv`, `curl` and an isolated Python 3.11 environment at `.cache/isaac-env`. On this workstation, that environment occupies about 18 GiB. Allow additional space for downloads, shaders and recordings.

The [team’s lw_cafe setup](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/6c385e31553211f08b45afd7073131e52db5316b/lw_cafe) uses [Isaac Sim 5.0.0.0](https://pypi.org/project/isaacsim/5.0.0.0/). This adapter uses that release directly, without Isaac Lab, LW-BenchHub, training weights or the Jetson bridge. Review the [NVIDIA Omniverse license](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-omniverse-license-agreement/) before installation. Run the installer interactively so Kit can request acceptance on first import.

```bash
cd ~/humanoid/prometheus-auto-coffee
if [ ! -d ../UnifoLM-WLA-Prometheus ]; then
    git clone https://github.com/i2ca/UnifoLM-WLA-Prometheus.git ../UnifoLM-WLA-Prometheus
fi
./install_isaacsim.sh
```

Keep the sibling checkout available. The [scene](../isaac_scene.py) references the mug, kettle, electric base, filter, jar, lid and textures in `lw_cafe/objetos_usd`. The [downloader](../tools/isaac_assets.py) verifies SHA-256 hashes for four [fixed-base Unitree G1 and Dex3 layers](https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds/tree/7df6282bb9524d1bf2f846636e6e9d2f684bbbed/assets/robots/g1-29dof-dex3-base-fix-usd) under `.cache/isaac-assets`. Third-party assets retain their upstream terms.

### Workstation compatibility

The development machine has an Intel Core Ultra 9 275HX, 61 GiB of system memory, an RTX 5080 Laptop GPU with 16 GB of VRAM, NVIDIA driver 580.178.04 and Vulkan ray tracing. The coffee scene uses CPU PhysX and RTX camera rendering. Headless operation still needs the GPU.

During a heating interval, one sample showed 2,205 MiB of GPU memory and approximately 6 GiB of resident host memory for the Kit process. Startup and shader compilation can have higher peaks.

The bundled Warp 1.7.1 reports a CUDA `cuDeviceGetUuid` entry-point error on this driver at startup. Kit subsequently detected the RTX device and produced RGB-D and front exposures. This test covers the CPU physics and RTX rendering paths only. It does not establish compatibility with Warp kernels or GPU training.

Ubuntu 26.04.1 is newer than the Ubuntu 22.04 and 24.04 configurations in [NVIDIA’s requirements for the adjacent 5.1 release](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html). Treat this host as experimental. If `libxml2.so.2` is missing, the installer uses `dpkg-deb` to [extract verified Ubuntu libraries](../tools/isaac_compat.sh) under `.cache/isaac-compat`. Only the Kit child process adds that directory to its library path.

## Choose the simulator

Change just the top-level `simulator` value in the active YAML file. Leave `real_robot` false.

```yaml
simulator: isaacsim
```

Then use `./prometheus --execute` as usual. Alternatively, keep the default profile and choose one command per run.

```bash
# Check selection offline, without loading Kit
./prometheus --simulator isaacsim --execute --list-stages

# Inspect the head RGB-D and front camera without enabling motion
./prometheus --simulator isaacsim --no-execute --no-enable-poses

# Enable arm positioning and the selected sequence
./prometheus --simulator isaacsim --execute --video

# Return to MuJoCo for this run
./prometheus --simulator mujoco --execute
```

On the execution run, check **Isaac Sim** in the terminal and **SIM** in the console. Select **Move to initial pose**, wait for the measured posture, then select **Init tasks**. This sends observations to Astra and consumes model quota. Follow the [supervision and stop procedure](workflow.md#control-at-a-task-boundary). Add `--only-task 1` for a single lift. Switching simulators starts a fresh scene.

The `isaacsim` section in [config.yaml](../config.yaml) supplies the following options. Each key also accepts a command-line override such as `--camera-fps 10`. Relative paths start at the repository root.

| Key | Purpose |
| --- | --- |
| `isaac-python` | Interpreter with Kit and the NVIDIA packages. |
| `robot-usd` | Entry layer for the fixed-base G1 with both Dex3 hands. |
| `objects-dir` | Folder with the team's coffee models and textures. |
| `physics-hz` | PhysX steps per simulated second, a positive multiple of 50. The default 250 gives five steps per servo period. |
| `camera-fps` | Requested camera rate from 1 to 50 Hz, default 15. |
| `front-camera` | Extra operator view, enabled by default. Use `--no-front-camera` to reduce rendering load. |
| `startup-timeout-s` | Time for Kit, shaders and valid sensor samples, default 300 seconds. |

The first launch may spend several minutes compiling shaders. Inspect `isaacsim.log` in the printed run directory. If compilation is still progressing at timeout, retry with `--startup-timeout-s 600`. Missing assets, worker errors and stale measurements stop startup or control. The adapter never silently switches devices.

For a supervised run, avoid starting another Kit application while the robot moves. Shader compilation during another session caused a command timeout on the test machine. The existing 100 ms default command watchdog stays active. Compare the elapsed PhysX time and wall time printed in the worker log every 30 simulated seconds.

## I/O and test coverage

The [host adapter](../isaac_io.py) starts one [local worker](../isaac_worker.py) with two private Unix socket pairs. One carries commands and telemetry. The other transports images. The worker knows no tasks. It receives bounded joint targets, gravity compensation and stop requests. The [arm adapter](../isaac_arm.py) maps the 43 joint channels to PhysX, with joint 20 passive.

Both RTX cameras render 640 × 360 color. The adapter adds 60 black rows above and below each image to match the console's 640 × 480 canvas without stretching or cropping. The head camera's optical depth stays aligned at 640 × 360. Only the depth visualization receives the same padding. Click the live image to cycle through head color, depth and front color. The front camera is for the operator only.

The [bench sensors](../isaac_sensors.py) convert contact impulses into pad and support readings. The mug and kettle move through contact. The [handle switch](workflow.md#operate-the-handle-switch-in-simulation) slides along the kettle's local vertical axis against a spring. Its sensor measures displacement relative to the kettle so lifting and pouring do not count as a press. The local controller receives sensor measurements without access to USD object poses. Simplified collision shapes, motor temperature estimates, heat and fluid transfer can behave differently from the real station. A successful simulated run cannot establish a safe physical grasp.

The imported scans use the dimensions and axes of the calibrated station. The mug has a dark enamel lip and the tabletop is blue to preserve contrast under RTX lighting. The shared image checks still estimate rim position after release. The liquid model integrates discharge, interception, drainage and spills from measured body transforms. There is no rendered water stream or fluid particle solver.

```bash
# Adapter contracts without Kit, a model request or a robot connection
./prometheus test test_isaac_io.py test_isaac_arm.py test_isaac_sensors.py

# Run the GPU trials with offline model responses, one station at a time
PROMETHEUS_TEST_ISAACSIM=1 ./prometheus test -s test_isaac_live.py

# Check tasks 1–3 through release of the handle switch while heating
PROMETHEUS_TEST_ISAACSIM=1 ./prometheus test -s test_isaac_live.py -k handle_switch

# Check the direct transition from task 2 to 5 and continue through serving
PROMETHEUS_TEST_ISAACSIM=1 ./prometheus test -s test_isaac_live.py -k preboiled

# Check only rest → initial → rest with the front camera disabled
PROMETHEUS_TEST_ISAACSIM=1 ./prometheus test -s test_isaac_live.py -k poses
```

The [integration tests](../test_isaac_live.py) use the built-in scene and simulator settings. The full cold run requests all nine tasks. The shorter `handle_switch` run checks that the heater remains on after the fingertip withdraws. The [preboiled run](workflow.md#go-from-mug-placement-to-kettle-pickup-in-simulation) skips heating and waiting. Runs that reach task 5 check for an upright, seated kettle and zero handle force above the handle before descent.

Fixed pixel proposals and command examples replace the model calls. The simulator still has to supply images, depth, contact and motion evidence. Inspect `runs/isaacsim-test-*/`, `runs/isaacsim-handle-*/` or `runs/isaacsim-preboiled-*/` for `head.mp4`, camera frames, events and the first failed check, if any. Only a verified task counts as completed. These tests do not evaluate live Astra decisions.
