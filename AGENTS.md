# Prometheus Auto Coffee · Workstation and DGX handoff

Work in `~/humanoid/prometheus-auto-coffee`. Speak Brazilian Portuguese with Alberto and keep code, tests and documentation in English. Reading this file alone authorizes no robot access, image upload or motion.

## Current task

Develop **one controller** for the simulated and physical Prometheus. The [shared pickup guide](docs/shared-pickup.md) explains how the operator, Astra and the local servo cooperate. Start with the empty mug. The [DGX changes](https://github.com/i2ca/prometheus-auto-coffee/commit/95195e0) introduced D435i depth, pose presets and checks for the physical right-hand trial. The shared controller now uses these observations through either device adapter.

- Use `./prometheus pickup --sim` on the development machine. **The shipped profile selects simulation.** Pickup requires `--real` or an explicitly named physical [profile](README.md#configure-a-run) for physical I/O. Check `--show-config` before running a new profile. Do not commit private station files.
- Keep policy, image interpretation, planning, control, feedback and recording common. Add I/O to [robot_io.py](robot_io.py) and its adapters. Never send a simulated object pose to the controller or replay simulator targets on hardware.
- [Stage 1](docs/shared-pickup.md) is the only shared manipulation skill. The [five-stage demo](docs/skills.md) includes a kettle handle grasp and optional human heating with `--stages 1,2,4,5`. The real switch placement differs. [Original request](docs/initial-prompt.md) · [Sources and wikis](docs/sources.md).
- The older `./prometheus coffee` console connects to physical streams even though its task buttons run simulation. `pickup-check` and `dex3` also contact hardware. Avoid these for simulator-only work.

## Resume offline

The sibling checkouts `../UnifoLM-WLA-Prometheus` and `../prometheus-vla` contain the Jetson services and source scene. No external weights are needed. Inspect the current branch and local edits. Preserve private station files and the existing Python 3.12 environment. See [setup](README.md#run-from-a-fresh-clone) for a fresh clone.

```bash
cd ~/humanoid/prometheus-auto-coffee
git status -sb
git log -1 --oneline
uname -m
./prometheus test
./prometheus verify
./prometheus pickup --sim --list-stages
./prometheus pickup --real --list-stages
.venv/bin/python -c 'from gpt_cli import resolve_codex; print(resolve_codex())'
```

Both previews exit before connecting. CLI discovery checks PATH and native VS Code bundles for Linux x64 and ARM64. A model call consumes quota. For a requested end-to-end test with synthetic images, use `./prometheus pickup --sim --execute --guide --review --video`. See the [recorded trial](demo/pickup/head.mp4) and [independent measurements](demo/pickup/simulation-metrics.json). The new guidance and review were exercised in simulation only.

## On the DGX

Read the [physical operator guide](docs/real-robot.md) and the sibling `../UnifoLM-WLA-Prometheus/docs/wiki/Robo-G1.md`. When live observation is requested, begin with `./prometheus pickup --real` in read-only Shadow. Verify the actual D435i stream, aligned depth, timestamps, joint and Dex3 readings, thermal channels and stop state. Check the **measured** profiles in `config/local/`. Never overwrite them with simulation values. Confirm that sharing images and telemetry is appropriate before requesting Astra.

In the measured initial pose with an open right hand, compare a fresh plan against independent mug and table measurements. Report missing inputs, discrepancies and interlock messages. Keep private URLs, images, calibration, credentials and runs local. Use [Station.snapshot](real.py) and [the web UI](web/station.js) to extend feedback.

For separately authorized physical work, follow the [supervised procedure](docs/real-robot.md#one-supervised-trial) and [Unitree guidance](https://github.com/unitreerobotics/unitree_robotskills#6-safety). The local operator needs exclusive control, a clear workspace and the physical stop within reach. A remote desktop cannot provide that stop. One confirmed click starts a pickup. Releasing the mouse does not stop it. Presets can move both hands, arms and waist. Never rearm or retry automatically. The new model check can stop the approach with the arm extended. Confirm the local recovery procedure first.
