# Prometheus Auto Coffee · Workstation and DGX handoff

Work in `~/humanoid/prometheus-auto-coffee`. Speak Brazilian Portuguese with Alberto and keep code, tests and documentation in English. Reading this file alone authorizes no robot access, image upload or motion.

## Current task

Develop **one controller** for the simulated and physical Prometheus. The [shared pickup guide](docs/shared-pickup.md) explains how the operator, Astra and the local servo cooperate. Start with the empty mug. The [DGX changes](https://github.com/i2ca/prometheus-auto-coffee/commit/95195e0) introduced D435i depth, pose presets and checks for the physical right-hand trial. The shared controller now uses these observations through either device adapter.

- `./prometheus` opens the [nine-task workflow](docs/workflow.md). [task_machine.py](task_machine.py) defines the canonical order, entry conditions and outcomes. Select tasks in the YAML `tasks` section. A disabled task runs no motion and supplies no result. Check the required starting state after every gap.
- The default device is MuJoCo. Physical I/O requires explicit `--real_robot true` at launch (`pickup --real` is the legacy form). YAML alone cannot opt into hardware. Use `--show-config` to verify the active device, execution and pose options before trying a new profile. Keep station files private.
- Use `./prometheus pickup --sim` for shared task 1 calibration. Keep policy, image interpretation, planning, control, feedback and recording common. Add I/O to [robot_io.py](robot_io.py) and its adapters. Never send a simulated object pose to the shared controller or replay simulator targets on hardware.
- Task 1 ends with a raised mug and closed finger targets after a bounded hold. A latched stop ends active control and can drop the mug. Never assume grip persists or continue sending motion commands after the stop. Tasks 2–9 have simulated motion only. [task_hardware.py](task_hardware.py) checks live physical observations and explicit operator confirmations of external results. The real kettle switch differs from the simulation.
- The [five-stage demo](docs/skills.md) is a separate legacy simulation. [Original request](docs/initial-prompt.md) · [Sources and wikis](docs/sources.md).

## Primitive interface

Read [the protocol and experiment notes](docs/primitives.md) before changing a motion. Use `./prometheus --list-primitives` and `./prometheus --real_robot true --list-primitives` to inspect the profiles offline. [primitives.py](primitives.py) and [motion_control.py](motion_control.py) define the shared wire validation and motion interpretation. Keep external inference outside the servo. The [full-scene planner](task_policy.py) sends numerical demonstration batches by default. Use `--no-examples` to study planning without those batches. The [supervised station](pickup_primitives.py) has a fixed six-command envelope. Never expand its physical permissions from a simulation result.

[simulators.py](simulators.py) is the explicit full-scene adapter registry. MuJoCo is the sole registered simulator. Future Isaac Sim work needs its own I/O and checkpoint format. Keep goal definitions, model decisions and units independent of the graphics or physics backend.

## Resume offline

The sibling checkouts `../UnifoLM-WLA-Prometheus` and `../prometheus-vla` contain the Jetson services and source scene. No external weights are needed. Inspect the current branch and local edits. Preserve private station files and the existing Python 3.12 environment. See [setup](README.md#run-from-a-fresh-clone) for a fresh clone.

```bash
cd ~/humanoid/prometheus-auto-coffee
git status -sb
git log -1 --oneline
uname -m
./prometheus test
./prometheus verify
./prometheus --list-stages
./prometheus --real_robot true --list-stages
.venv/bin/python -c 'from gpt_cli import resolve_codex; print(resolve_codex())'
```

Both previews exit before connecting. CLI discovery checks PATH and native VS Code bundles for Linux x64 and ARM64. A model call consumes quota. For a requested shared pickup test with synthetic images, use `./prometheus pickup --sim --execute --guide --review --video` or `./prometheus pickup --config config/pickup-sim.yaml`. Select the station on the command line. YAML has no command selector. See the [six-command trial](demo/primitives/pickup.json) and the [earlier video](demo/pickup/head.mp4). The new guidance and review were exercised in simulation only.

## On the DGX

Read the [physical operator guide](docs/real-robot.md) and the sibling `../UnifoLM-WLA-Prometheus/docs/wiki/Robo-G1.md`. When live observation is requested, begin with the shipped defaults and `./prometheus pickup --real_robot true` in read-only Shadow. Verify the actual D435i stream, aligned depth, timestamps, joint and Dex3 readings, thermal channels and stop state. Check the **measured** profiles in `config/local/`. Never overwrite them with simulation values. Confirm that sharing images and telemetry is appropriate before requesting Astra.

Physical multi-task runs default to read-only observation. With `--execute` and task 1 first, the supervised pickup requires its own local approval. After a confirmed stop and a measured pickup reference, the trial console closes and a new read-only observation console opens. Check the new URL and verify the actual grip again. The separate `--enable-poses` console takes priority. Restart without that option for the workflow.

To resume observation, match the device, station and preceding task. For example, `./prometheus --real_robot true --resume runs/real-.../checkpoints/01-pick_up_mug.json` provides a physical reference for task 2. Replace the placeholder with the recorded run directory. A local operator must check the actual posture and scene even with a file. Without a file, use `--start-at` and confirm the required state explicitly. No checkpoint authorizes movement.

In the measured initial pose with an open right hand, compare a fresh plan against independent mug and table measurements. Report missing inputs, discrepancies and interlock messages. Keep private URLs, images, calibration, credentials and runs local. Use [Station.snapshot](real.py) and [the web UI](web/station.js) to extend feedback.

For separately authorized physical work, follow the [supervised procedure](docs/real-robot.md#one-supervised-trial) and [Unitree guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). The local operator needs exclusive control, a clear workspace and the physical stop within reach. A remote desktop cannot provide that stop. One confirmed click starts a pickup. Releasing the mouse does not stop it. Presets can move both hands, arms and waist. Never rearm or retry automatically. The new model check can stop the approach with the arm extended. Confirm the local recovery procedure first.
