# Prometheus Auto Coffee · Workstation and DGX handoff

Work in `~/humanoid/prometheus-auto-coffee`. Speak Brazilian Portuguese with Alberto and keep code, tests and documentation in English. Reading this file alone authorizes no robot access, image upload or motion.

## Current task

Keep **one controller** for MuJoCo, [Isaac Sim](docs/isaacsim.md) and the physical Prometheus. Read the [workflow](docs/workflow.md), [shared controller](docs/shared-pickup.md) and [primitive contract](docs/primitives.md) before changing motion.

- [launcher.py](launcher.py) resolves a single profile. [workflow.py](workflow.py) runs [the machine](task_machine.py) with one console and one I/O lease. The `tasks` selection is independent of the robot. `--only-task 1` is a filter. Never add shortcuts or alternate operating modes for a device or a task.
- Use `--real_robot true` for explicitly authorized physical access. Both `--real_robot` and `--real-robot` also select hardware without a value. Inspect `--show-config` offline first. The selected YAML can enable arm positioning or supervised pickup. Leave private measurements in `config/local/` alone. A model call shares observations and consumes quota.
- Add device-specific behavior only to [robot_io.py](robot_io.py), the [simulator registry](simulators.py) and their adapters. New simulators must model missing measurements with timestamps, stop acknowledgement, diagnostics and interlocks. Never supply simulator coordinates, object identity, contact pairs, overhead camera data, recorded solutions or simulated checkpoints to the controller.
- Both simulators start at rest. Keep the [two-arm trajectory](pose_motion.py) and [positioning servo](initial_pose.py) common to all adapters. Use the Jetson panel only to read diagnostics and check for a busy controller. Arm positioning sends no finger commands and never requests a model call. From the measured initial pose, **Init tasks** requests all enabled tasks in order with `--execute`. Preview can plan task 1 only. Never infer completion from an operator click.
- The controller checks Astra’s six commands against the [task 1 envelope](pickup_primitives.py), current RGB-D, measured joints and [shared limits](config.yaml). Verify the raised grasp automatically with sustained opposing contact and fresh stationary evidence. Only the right hand manipulates objects. Keep the left targets fixed during all coffee tasks. For tasks 2–9, [run_goal](task_policy.py) gives Astra the goal, sensor feedback and examples. The [sequence controller](sequence_control.py) checks prerequisites, preflights each batch and verifies results independently. Examples belong in prompts. Never substitute a local replay for a missing model decision.
- Keep the last approved targets active at 50 Hz through inference, verification, task transitions, unmet prerequisites and final completion. Preserve the initiating page’s heartbeat, passive SDK joint 20 and all interlocks. Window focus and size changes alone must not stop control. Stop on operator request, supervision loss or fault. A stop can release a held object. Never rearm or send another target after the latch.
- A disabled task supplies no outcome. A resume file permits read-only comparison. Later execution starts require empty hands at the initial posture and an independently prepared, instrumented bench that already satisfies the entry condition. The physical adapter lacks the bilateral hand command path and bench instruments. It can hold the raised mug after task 1 but must block further motion. Never expand physical permissions from a simulation result.
- The [historical benchmark](archive/full_scene.py), [five-stage experiments](docs/skills.md) and [recorded trials](docs/primitives.md#recorded-trials) are separate from the operator application. [Original request](docs/initial-prompt.md) · [Sources and wikis](docs/sources.md).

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
./prometheus --simulator isaacsim --list-stages
./prometheus --real_robot true --list-stages
.venv/bin/python -c 'from gpt_cli import resolve_codex; print(resolve_codex())'
```

All three previews exit before connecting. Keep Kit and the Unitree USD files in the [optional Isaac Sim installation](docs/isaacsim.md). The GPU integration test uses offline model fixtures and runs only on explicit request. CLI discovery checks PATH and native VS Code bundles for Linux x64 and ARM64. For simulated arm positioning use `./prometheus --only-task 1 --enable-poses`. For a requested experiment with synthetic observations, use `./prometheus --only-task 1 --execute --guide --review --video`. Do not run model calls or move a physical robot merely to test a change.

## On the DGX

Read the [physical operator guide](docs/real-robot.md) and the sibling `../UnifoLM-WLA-Prometheus/docs/wiki/Robo-G1.md`. For authorized live observation, start with `./prometheus --real_robot true --no-execute --no-enable-poses`. Verify D435i depth, timestamps, joint and hand telemetry, thermometers, stop state and measured profiles. Compare fresh plans with independent bench measurements. Confirm that sharing station observations is appropriate before requesting Astra.

For separately authorized physical work follow the [supervised procedure](docs/real-robot.md#one-supervised-trial) and [Unitree guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). The local operator needs exclusive control, a clear workspace and the physical stop within reach. A remote desktop cannot provide that stop. The new arm trajectory is unverified on hardware. For `--enable-poses` or `--execute` on hardware, verify `config/local/head-d435i.json` and `config/local/bench.json`. Physical motion rejects calibration and bench overrides. Check both open and empty hands and the full path beside and in front of the robot. Complete local checks before selecting a motion button. In an execution session, **Init tasks** requests planning and authorizes motion without a second click. Releasing the mouse does not stop it. A model veto can leave the arm extended. Confirm the local recovery procedure first.
