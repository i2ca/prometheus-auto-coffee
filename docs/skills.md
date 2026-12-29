# Five-stage simulation archive

[Project overview](../README.md) · [Initial request](initial-prompt.md) · [Source revisions](sources.md)

Use the [nine-task workflow](workflow.md) for current runs, YAML selection and checkpoints. This page reproduces the original five-stage recordings. In this archive, stage 3 includes heating through cutoff, stage 4 lifts the kettle and stage 5 pours and straightens it.

## Running experiments

The following commands run from the repository root after installation. Use a new output directory for each run. No network connection is needed for these examples.

```bash
.venv/bin/python run.py runs/nominal --mode local --through 5 --video
.venv/bin/python verify.py runs/nominal
.venv/bin/python run.py runs/shifted-test --mode local --through 5 \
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

Use `./prometheus --list-stages --through 5` to see the archive IDs. For `local`, `gpt` or `head`, specify `--through N` or `--stages 1,2,4,5` without `--config` to select the archive runner. Space-separated IDs also work. Add `--list-stages` to preview the plan without creating a run or calling GPT.

```bash
./prometheus local --through 5 --video
./prometheus gpt --stages 1,2,4,5 --list-stages
```

Stage IDs must be unique and ascending. In the initial scene, placement requires pickup, lifting the kettle requires a seated mug, and pouring requires a lifted kettle. A run can stop early.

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

## Kettle handle grasp

[Watch the grasp from both sides](../demo/videos/04-kettle.mp4). The close-up tracks the handle, with orange for the handle and blue for the fingers. Only the inset uses these colors. The model sees the original camera images.

The wrist approaches the +Y side of the kettle. Six waypoints in `skills.HANDLE_PATH` coordinate wrist translation, yaw and seven finger joints. The first pose straddles the handle. The next five curl the index and middle fingers into the gap, with the thumb on the opposite side. The wrist finishes at about −18° yaw. The controller adds a small amount of flexion to seat the handle against the palm. The lift preserves that wrist orientation and the pour rotates it around the spout. The kettle remains a free body. Friction, torque limits and kettle mass are unchanged.

[HandleSensor](../handle.py) reads MuJoCo contact pairs and measured link transforms. It counts only the vertical handle and distinguishes the palm mesh from the wrist. For each distal finger segment, it checks that the first 40 mm of its centerline crosses the handle's midplane on the inner side of the bar, between the crosspieces. This check follows the handle as the kettle tilts. Simulator state is used to veto an incomplete grasp and score the motion. The approach itself uses the visually estimated lid center and a fixed handle orientation.

The [stage report](../demo/report.json) records `palm_on_handle`, `handle_fingers`, `fingers_through_handle` and `wrapped_s`. The last value is the current uninterrupted duration of a supported wrap above the lift threshold. Contact can shift between phalanges under load. The [regression tests](../test_coffee.py) check that the two fingers stay inside during the nominal lift and pour and that the hand touches only the vertical bar. In a separate test, a lid estimate biased by +8 mm in X and +1 mm in Y leaves only two fingers in contact and stops the lift.

Run `.venv/bin/python fit_grasp.py` to reproduce the final unloaded pose. It minimizes signed distances to the bar for the palm, thumb and both segments of the index and middle fingers. It also checks clearance from the kettle body, lid and handle crosspieces, and applies the configured preload to check joint limits. The fit uses an offline copy of the scene and prints proposed values. A different handle shape or orientation requires a new fit, approach, load test and spout calibration. This model does not include the real handle-mounted switch.

## What each stage checks

The [monitor](../monitor.py) rejects prohibited contacts. The runner checks a stage before advancing and checks it again after a 0.56 s hold. The thresholds below describe the reference simulation.

1. **Lift the mug.** Maintain more than 50 mm clearance with at least two right fingers in contact and the mug axis close to vertical for over 0.4 s.
2. **Place and release.** Maintain support contact within 15 mm of the filter axis and within 1 mm of the nominal seat height, with the mug upright and the right hand clear for over 0.4 s.
3. **Heat the water.** Obtain more than 2.8 mm button travel with contact force over 0.5 N for at least 40 ms, activate the heater and reach its automatic cutoff.
4. **Lift the kettle.** Before lift, require three fingers and the palm on the bar and both long fingers through the opening. Clear the base and maintain the wrap with palm contact and at least two fingers touching the bar for over 0.5 s above the lift threshold. Finish below 8° tilt with the mug seated.
5. **Pour and straighten.** Reach at least 58° tilt, deliver the jet to the filter for at least 1.5 s with both objects supported as intended, collect more than 10 mL with less than 0.1 mL modeled spillage and return below 8° tilt.

## Reading the evidence

Each [decision](../demo/decisions/) includes the exact panel, prompt and JSON response record. The reference episode has 20,770 physics steps at 500 Hz. The [log](../demo/frames.jsonl) samples every 20 steps. Each row includes `qpos`, `qvel`, joint targets, actuator forces, switch color and flow. The 1,038 samples cover 41.52 seconds of the 41.54-second episode. [record.py](../record.py) uses these samples to render the videos. The log is for offline analysis.

The [checksums](../demo/SHA256SUMS) cover the reference artifacts. To verify the files themselves, run `(cd demo && sha256sum -c SHA256SUMS)`. Run `./prometheus verify` from the repository root to compare the decoded footage to the expected frame counts and check the logs. For episodes with wrap measurements, the verifier reconstructs the hand and kettle from the saved joint positions. It checks the two fingers inside the handle after lift and during flow, and reports how many pouring frames also have palm and finger contact. The reference recording shows a wrap in all 133 pouring frames.

## What to investigate before hardware trials

- **Perception.** The original GPT policy uses an overhead RGB camera in addition to the head and external views. The [head-camera experiment](head-vision.md) tests localization with one view. Measure calibration drift, occlusion and errors in the estimated object centers. Test whether the onboard cameras alone can support the same decisions.
- **Contact and load.** The simulation sets the finger friction coefficient to 2 and uses torsional and rolling resistance. Peak numerical contact overlap was 0.82 mm. Four right-hand finger motors reached their simulated torque limits in the recorded samples. No left-hand finger motor reached its limit in those samples. Review actuator duty, grip force, grasp stability and camera-mount clearances with the hardware team. The simulated trajectories are specific to this model and workstation.
- **Thermal and liquid assumptions.** The heater clock runs at 100× while energized. The kettle has a constant mechanical mass of 1 kg. The [liquid model](../kettle_liquid.py) starts with 700 mL and 10 g of grounds, caps the flow at 24 mL/s and uses a drainage coefficient of 1.6. It approximates a ballistic stream, retention and drainage. It omits sloshing, changing payload inertia and extraction chemistry.
- **Scope.** The simulated pelvis is fixed. The archive ends with the kettle upright in the hand. The [nine-task simulation](workflow.md) also returns the kettle, lifts the filled mug and serves it. Walking, balance, jar opening, dosing and failure recovery require separate work. On the [physical G1](real-robot.md), only the empty-mug pickup has a motor controller.
