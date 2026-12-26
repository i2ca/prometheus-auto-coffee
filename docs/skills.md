# Running and extending the coffee skills

[Project overview](../README.md) · [Initial request](initial-prompt.md) · [Source revisions](sources.md)

## Running experiments

The following commands run from the repository root after installation. Use a new output directory for each run. No network connection is needed for these examples.

```bash
.venv/bin/python run.py runs/nominal --mode local --video
.venv/bin/python verify.py runs/nominal
.venv/bin/python run.py runs/shifted-test --mode local \
    --cup .325 -.181 --filter-xy .337 -.018 --kettle .331 .152
.venv/bin/python record.py runs/shifted-test
.venv/bin/python verify.py runs/shifted-test
```

Use `--through N` to run the first N stages. A partial run has `complete: false` in its report, even if every requested stage passed. The video verifier expects a full recording. Use `--window` for the interactive 3D view. The window uses a separate copy of the display state.

| Object | Nominal XY in meters | Second layout |
| --- | --- | --- |
| Mug | (0.330, −0.190) | (0.325, −0.181) |
| Dripper | (0.340, −0.014) | (0.337, −0.018) |
| Kettle | (0.335, 0.150) | (0.331, 0.152) |

The table is 0.785 m above the floor. In the simulation frame, +X points forward from the robot, +Y points to its left, and +Z points up. These CLI coordinates set the initial scene. In the original `local` and `gpt` modes, the controller estimates XY from a 960 × 720 orthographic RGB image at 1 mm per pixel. [Head mode](head-vision.md) uses a perspective camera and separate projection geometry. The visual detector assumes the current shapes, camera calibration and lighting.

## Stage selection

Use `./prometheus --list-stages` to see stage IDs. Add `--list-stages` to a simulation command to preview the chosen plan without creating a run or calling GPT. The `local`, `gpt` and `head` commands accept `--stages 1,2,4,5` or `--stages 1 2 4 5`. Choose either `--stages` or `--through`. Stage IDs must be unique and ascending. In the initial scene, placement requires pickup, lifting the kettle requires a seated mug, and pouring requires a lifted kettle. A run can stop early.

If stage 4 is requested without stage 3, a simulated human starts heating after stage 2. By default this is automatic. Add `--wait-for-human` to pause the simulation clock until Enter in the terminal. Ctrl+C or a closed input stream stops the run. Both modes leave the robot arms at rest through heating and require automatic cutoff. The simulator models a human start signal, with no physical button contact by the robot and no animated human. No switch coordinates or switch command are requested. A complete assisted run uses four localization calls in `head` or seven action selections in `gpt`.

`report.json` lists `robot_stages`, `human_kettle` and the actual robot commands. For assistance, stage 3 records `actor="human"` and `assistance="simulated"` or `"confirmed"`. The five-stage timeline stays intact, so `complete` describes the full process and can include assistance. The video labels stage 3 as human assistance and keeps the filename `03-switch.mp4`. Waiting for terminal input adds no frames.

## Reuse the skills

Each function in [skills.py](../skills.py) takes an [engine.Sim](../engine.py) instance and uses its existing state. Distances are in meters, durations in seconds and pour angles in degrees.

| Function | Parameters to vary | Assumptions |
| --- | --- | --- |
| `pick_cup(sim, xy, height)` | Mug center and lift height | Right-hand lateral grasp on an 80 mm diameter body. Can be split into `reach_cup` and `lift_cup`. |
| `place_cup(sim, xy, cup_xy, seat, clearance)` | Dripper center, measured mug center, support height and lateral clearance | Measure the mug again after lifting to account for movement within the grasp. |
| `press_switch(sim, xy, z, stroke)` | Center, height and commanded finger travel | The left middle finger depresses a spring-loaded vertical plunger. The runner waits for the simulated heater cutoff. |
| `pick_kettle(sim, xy, height)` | Kettle center and lift height | Handle facing +Y. Can be split into `reach_handle` and `lift_kettle`. |
| `pour(sim, xy, tilt, hold, return_upright)` | Dripper center, tilt, hold time and return behavior | The spout follows a curved path. When `return_upright=False`, pass the returned path to `straighten(sim, arc)` to stop pouring. |

This example runs the first two skills directly with local vision. It uses the upstream camera identifier `mapa`. The scene preserves the original MJCF identifiers so existing tooling can still find the same robot links and utensils.

```python
from engine import Sim, mj
from monitor import Bench
from skills import pick_cup, place_cup
from vision import detect

sim = Sim()
bench = Bench(sim)
sim.hook = bench.update
sim.wait(0.5)
with mj.Renderer(sim.m, 720, 960) as camera:
    camera.update_scene(sim.d, camera="mapa")
    pick_cup(sim, detect(camera.render(), "mug"))
    assert bench.passed(1)
    camera.update_scene(sim.d, camera="mapa")
    image = camera.render()
    place_cup(sim, detect(image, "grounds"), detect(image, "mug"))
    assert bench.passed(2)
```

To adapt the handle geometry, run `.venv/bin/python fit_grasp.py`. It estimates a three-finger grasp and controller preload from signed distances and contact Jacobians in an offline copy of the scene. The fit prints proposed values for review. It leaves the simulation and skill definitions unchanged.

## What each stage checks

The [monitor](../monitor.py) rejects prohibited contacts. The runner checks a stage before advancing and checks it again after a 0.56 s hold. The thresholds below describe the reference simulation.

1. **Lift the mug.** Maintain more than 50 mm clearance with at least two right fingers in contact and the mug axis close to vertical for over 0.4 s.
2. **Place and release.** Maintain support contact within 15 mm of the filter axis and within 1 mm of the nominal seat height, with the mug upright and the right hand clear for over 0.4 s.
3. **Heat the water.** Obtain more than 2.8 mm button travel with contact force over 0.5 N for at least 40 ms, activate the heater and reach its automatic cutoff.
4. **Lift the kettle.** Clear the base, maintain at least two left fingers in contact for over 0.5 s above the lift threshold, and finish below 8° tilt. The mug must remain seated.
5. **Pour and straighten.** Reach at least 58° tilt, deliver the jet to the filter for at least 1.5 s with both objects supported as intended, collect more than 10 mL with less than 0.1 mL modeled spillage and return below 8° tilt.

## Reading the evidence

Each [decision](../demo/decisions/) includes the exact panel, prompt and JSON response record. The reference episode has 20,070 physics steps at 500 Hz. The [log](../demo/frames.jsonl) samples every 20 steps. Each row includes `qpos`, `qvel`, joint targets, actuator forces, switch color and flow. The 1,003 samples cover 40.12 seconds of the 40.14-second episode. [record.py](../record.py) uses these samples to render the videos. The log is for offline analysis.

The [checksums](../demo/SHA256SUMS) cover the reference artifacts. To verify the files themselves, run `(cd demo && sha256sum -c SHA256SUMS)`. Run `./prometheus verify` from the repository root to compare the decoded footage to the expected frame counts and check the logs.

## What to investigate before hardware trials

- **Perception.** The original GPT policy uses an overhead RGB camera in addition to the head and external views. The [head-camera experiment](head-vision.md) tests localization with one view. Measure calibration drift, occlusion and errors in the estimated object centers. Test whether the onboard cameras alone can support the same decisions.
- **Contact and load.** The simulation sets the finger friction coefficient to 2 and uses torsional and rolling resistance. Peak numerical contact overlap was 0.82 mm. Five finger motors reached their simulated torque limits during parts of the reference episode. Review actuator duty, pinch force, grasp stability and camera-mount clearances with the hardware team. The simulated trajectories are specific to this model and workstation.
- **Thermal and liquid assumptions.** The heater clock runs at 100× while energized. The kettle has a constant mechanical mass of 1 kg. The [liquid model](../kettle_liquid.py) starts with 700 mL and 10 g of grounds, caps the flow at 24 mL/s and uses a drainage coefficient of 1.6. It approximates a ballistic stream, retention and drainage. It omits sloshing, changing payload inertia and extraction chemistry.
- **Scope.** The pelvis is fixed. The run ends with the kettle upright in the hand. Walking, balance, jar opening, dosing, replacing the kettle, failure recovery and hardware interlocks require separate work. This repository has no physical robot driver.
