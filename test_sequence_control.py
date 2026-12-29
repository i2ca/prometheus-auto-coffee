"""Run sensor-verified Astra batches through the controller and MuJoCo offline."""

from types import SimpleNamespace

import numpy as np
import pytest

from bench_vision import TableObservation
import real_motion
import robot_signals
import sequence_control
import sim_body
import sim_camera
import task_policy
from coffee_capabilities import COFFEE, INSTRUMENTED
from conftest import Clock
from engine import mj
from pickup_primitives import parse_pickup
from primitives import Command, parse_batch
from real_motion import PERIOD, MugPlan, run_trial
from sequence_control import Sequence
from sim_body import BENCH, SimBody
from task_machine import TASKS


def test_right_hand_only_for_manipulation():
    left = Command("shift", "left", "table", (0, 0, 1), 1.0)
    with pytest.raises(ValueError, match="Unsupported side"):
        parse_batch([left.as_dict()], INSTRUMENTED)
    for task in TASKS[1:]:
        for batch in sequence_control.examples(task):
            commands = parse_batch([cmd.as_dict() for cmd in batch], INSTRUMENTED)
            for cmd in commands:
                assert cmd.side == ("both" if cmd.op in ("hold", "wait_until") else "right")


def test_long_timeout_only_for_passive_bench_wait():
    wait = [Command("wait_until", "both", "boiled", (), 360).as_dict()]
    assert parse_batch(wait, INSTRUMENTED.restrict(["wait_until"]))
    with pytest.raises(ValueError, match="Duration"):
        parse_batch(wait, COFFEE)
    for cmd in (
        Command("hold", "both", "table", (), 360),
        Command("shift", "right", "table", (0, 0, 1), 360),
    ):
        with pytest.raises(ValueError, match="Duration"):
            parse_batch([cmd.as_dict()], INSTRUMENTED)


@pytest.mark.usefixtures("initial_arm_fixture")
@pytest.mark.parametrize("preboiled", [False, True], ids=["cold", "preboiled"])
def test_instrumented_sequence_with_offline_decisions(
    tmp_path, monkeypatch, pickup_reply, preboiled
):
    """Render on demand at decision boundaries. Keep 500 Hz physics and feedback."""
    clock = Clock()
    monkeypatch.setattr(real_motion, "time", clock)
    monkeypatch.setattr(sequence_control, "time", clock)
    # Drive pre-arm settling and sensor freshness from the same clock as
    # the trajectory. Host load must not change how many physics steps run.
    monkeypatch.setattr(sim_body, "monotonic", clock.monotonic)
    monkeypatch.setattr(robot_signals, "monotonic", clock.monotonic)
    with (
        SimBody(writable=True, clock=clock, preboiled=preboiled) as body,
        mj.Renderer(body.sim.m, 360, 640) as renderer,
    ):

        def read():
            renderer.update_scene(body.sim.d, camera="head_camera")
            rgb = np.pad(renderer.render(), ((60, 60), (0, 0), (0, 0)))
            return robot_signals.Frame(
                rgb,
                clock.time(),
                clock.monotonic(),
                config=sim_camera._CONFIG,
                intrinsics=sim_camera._INTRINSICS,
            )

        body.connect_bench()
        robot = SimpleNamespace(
            bench_port=body,
            planning_issues=lambda *args: [],
            projector=sim_camera.projector,
        )
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        # Typical RGB-D estimates from the updated head view, including fit error.
        plan = MugPlan(body.read(), (0.26448, -0.05486), BENCH, primitives=commands)
        app = SimpleNamespace(
            bench=BENCH,
            table=TableObservation(read(), plan.start, 0.058, np.eye(3), np.eye(3)),
            plan=plan,
            bridge=body,
            robot=robot,
            guard=lambda: None,
            update=lambda **kwargs: None,
            camera=SimpleNamespace(latest=read),
            event=lambda *a, **kw: None,
            directory=tmp_path,
            landmarks={"grounds": dict(raw_xy_m=[0.365, 0.025], plane_z_m=0.2595)},
        )
        origins = dict(
            grounds=np.array([0.36548, 0.024895, 0.0]),
            switch=np.array([0.41328, -0.23204, 0.0]),
        )
        seq = Sequence(app, origins, None)
        left_target = seq.target[15:29].copy()
        seq.baseline = run_trial(plan, body, app.guard, app.update)
        assert seq.condition(1)

        def tick():
            seq.tick(app.update)
            clock.sleep(PERIOD)

        def hold(seconds):
            for _ in range(max(1, round(seconds / PERIOD))):
                tick()

        def dispatch(job):
            path, done = job
            assert np.all(path[:, 15:29] == left_target)
            for sample in path:
                seq.target = sample
                tick()
            tick()
            done.set()

        # Test-only collision audit. A transient strike can move the kettle
        # and disappear before the next tactile reading reaches the planner.
        model = body.sim.m
        robot_geoms = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        kettle_geoms = model.body_rootid[model.geom_bodyid] == model.body("chaleira").id

        def check_approach(sim):
            a, b = sim.d.contact.geom.T
            assert not np.any(
                (robot_geoms[a] & kettle_geoms[b]) | (robot_geoms[b] & kettle_geoms[a])
            ), "The approach hit the kettle before the handle grasp"

        def decide(step, rgb, obs, caps, cancelled):
            assert rgb.shape == (480, 640, 3)
            assert caps.sides == ("right",)
            if seq.task.number == 2:
                placement = obs["measured"]["placement"]
                assert placement["margin_mm"] == 5
                if obs["prior_decisions"]:
                    assert placement["centered"] and placement["error_mm"] <= 5
                else:
                    assert placement["error_mm"] is None and not placement["centered"]
            if seq.task.number == 5:
                if not obs["prior_decisions"]:
                    body.sim.hook = check_approach
                elif len(obs["prior_decisions"]) == 1:
                    body.sim.hook = None
                    assert obs["measured"]["seated"] and obs["measured"]["kettle_upright"]
                    assert obs["measured"]["handle_force_n"] == 0
            step.mkdir(parents=True)
            hold(1)
            if obs["verified"]:
                return dict(action="finish", commands=[], evidence="Verified fixture.")
            previous = obs["prior_decisions"]
            assert not previous or "rejected_before_motion" not in previous[-1]
            assert len(previous) < len(obs["example_batches"]), obs["measured"]
            batch = obs["example_batches"][len(previous)]
            return dict(action="act", commands=batch, evidence="Offline fixture.")

        app.cancelled = SimpleNamespace(is_set=lambda: False, wait=hold)
        seq.pending = SimpleNamespace(put=dispatch)
        monkeypatch.setattr(task_policy, "ask", decide)
        for task in TASKS[1:]:
            if preboiled and task.number in (3, 4):
                continue
            seq.begin(task)
            assert seq.handle_grip == (task.number in (5, 6, 7))
            seq.run()
            hold(1)
            assert seq.verified(), task.id
            if task.number == 2:
                # Only the offline test oracle may inspect the simulated pose.
                assert body._appliance.audit()["filter_offset_mm"] <= 5
            if task.number == 5:
                assert body._appliance.audit()["wrapped"]
            if task.number == 7:
                # Contact loss alone must not trigger a switch of finger ranges.
                saved = seq.target.copy()
                seq.target[42] = robot_signals.hand_bounds(handle=True)[1][-1]
                assert not seq.verified()
                seq.target = saved
            assert body.armed and not body.read().panic

        sensors = body.instruments()
        assert sensors["service_supported"] and sensors["seated"]
        assert sensors["received_ml"] > 90 and sensors["spilled_ml"] == 0
        if preboiled:
            assert body._appliance.audit()["peak_switch_mm"] < 0.8
        else:
            assert clock.now > 360
