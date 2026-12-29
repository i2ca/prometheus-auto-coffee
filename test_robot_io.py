"""The same operator session, perception and policy work through either port."""

import json
import time
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

import gpt_cli
import head_vision
import real
import real_config
import robot_io
import sim_camera
import simulators
from cli_config import DEFAULTS
from pickup_primitives import parse_pickup
from pickup_review import PickupReview
from robot_limits import session_limits
from sim_body import BENCH, SimBody

AGAIN = {"decision": "observe_again", "commands": []}


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected access to hardware, private configuration or model")


def test_switch_is_explicit_and_resources_are_exclusive(monkeypatch):
    for arg in ("Bridge", "RealCamera"):
        monkeypatch.setattr(robot_io, arg, forbidden)
    for name in ("trial_bench", "default_bench", "camera_path"):
        monkeypatch.setattr(real_config, name, forbidden)
    options = DEFAULTS | {"robot-host": "127.0.0.1", "bench": "private", "calibration": "private"}
    args = robot_io.settings(options, execute=True)
    assert args.sim and not args.real and args.robot_host is args.calibration is None
    assert args.bench is BENCH
    controller = robot_io.controller_settings(args)
    assert set(vars(controller)) == {
        "backend", "bench", "guide", "review", "execute", "enable_poses", "level_table",
    }
    with pytest.raises(AttributeError):
        controller.execute = False
    with pytest.raises(ValueError, match="does not match"):
        real.Station(robot_io.PrometheusIO(None, None, args), args, None)
    with robot_io.open_robot(args) as robot:
        assert robot.backend == "sim" and robot.presets is not None
        assert robot.observe().state.ready
        assert not robot.body.armed
        with pytest.raises(RuntimeError, match="confirmed stop"):
            robot.read_only()
        robot.body.request_stop()
        view = robot.read_only()
        assert view.observe().state.panic
        assert not view.body.writable and not view.body.armed and view.presets is None
        assert not hasattr(view.body, "arm") and not hasattr(view.body, "send")
        assert view.camera is robot.camera
    assert not robot.camera.status()["ok"]


@pytest.mark.parametrize("physical", [True, False])
def test_preview_not_connected(physical, monkeypatch):
    for arg in ("Bridge", "RealCamera"):
        monkeypatch.setattr(robot_io, arg, forbidden)
    for name in ("trial_bench", "default_bench", "camera_path"):
        monkeypatch.setattr(real_config, name, forbidden)
    opts = DEFAULTS | {"real_robot": physical, "list-stages": True}
    args = robot_io.settings(opts, execute=True)
    assert args.backend == ("real" if physical else "sim")
    assert simulators.device_label(opts) == ("Prometheus" if physical else "MuJoCo")
    with pytest.raises(ValueError, match="preview"), robot_io.open_robot(args):
        pytest.fail("Preview opened the robot")
    args.sim = args.real
    with pytest.raises(ValueError, match="exactly one robot"):
        robot_io.configure_robot(args)


@pytest.mark.parametrize("field", ["calibration", "bench"])
def test_physical_execution_uses_only_local_confirmed_profiles(monkeypatch, field):
    monkeypatch.setattr(real_config, "trial_bench", forbidden)
    opts = DEFAULTS | {"real_robot": True, field: "my.json"}
    with pytest.raises(ValueError, match="confirmed"):
        robot_io.settings(opts, execute=True)


def test_fixture_must_match_the_approved_contact_threshold():
    with session_limits({"contact": {"validated_kpa": 2.1}}):
        with pytest.raises(ValueError, match="confirmation"):
            robot_io.settings(DEFAULTS, execute=True)
        assert robot_io.settings(DEFAULTS, execute=False).bench.contact_kpa == 1.922


def test_new_provider_only_supplies_io(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    fixture = SimpleNamespace(backend="sim", label="Fixture")
    configure = Mock()
    factory = Mock(return_value=nullcontext(fixture))
    provider = simulators.Simulator("Fixture", configure, factory)
    monkeypatch.setitem(simulators.SIMULATORS, "fixture", provider)
    opts = DEFAULTS | {"simulator": "fixture"}
    assert simulators.device_label(opts) == "Fixture"
    args = robot_io.settings(opts, execute=False)
    with robot_io.open_robot(args) as robot:
        assert robot is fixture
    configure.assert_called_once_with(args)
    factory.assert_called_once_with(args, None)
    with pytest.raises(ValueError, match="physical"):
        simulators.simulator(opts | {"real_robot": True})


@pytest.fixture
def observations(initial_arm_fixture):
    # Only this fixture knows the placement. The controller sees frames and state.
    with SimBody((0.300, -0.155)) as body, sim_camera.SimCamera(body) as camera:
        frames = [camera.latest()]
        deadline = time.monotonic() + 5
        while len(frames) < 6 and time.monotonic() < deadline:
            frame = camera.latest()
            if frame.timestamp > frames[-1].timestamp:
                frames.append(frame)
            time.sleep(0.01)
        assert len(frames) == 6
        return frames, body.read()


@pytest.fixture
def policy(monkeypatch):
    replies = []

    def ask(*args, **kwargs):
        return replies.pop(0)

    monkeypatch.setattr(head_vision, "resolve_codex", lambda: "fixture")
    monkeypatch.setattr(
        head_vision, "codex", lambda *a, **kwargs: {"mug": dict(u=498, v=283, visible=True, confidence=98)}
    )
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "fixture")
    monkeypatch.setattr(gpt_cli, "codex", ask)
    return replies


def make_station(tmp_path, backend, observations):
    frames, state = observations
    sequence = iter(range(100))

    def latest():
        index = next(sequence)
        return replace(frames[index % len(frames)], timestamp=1000.0 + index / 10)

    camera = SimpleNamespace(latest=latest, status=lambda: dict(ok=True, sensor="D435i"))
    body = SimpleNamespace(
        read=lambda: state,
        telemetry=lambda: state,
        send=forbidden,
        arm=forbidden,
        armed=False,
        stop_connected=False,
    )
    opts = DEFAULTS | {"real_robot": backend == "real", "list-stages": True}
    args = robot_io.settings(opts, execute=False)
    args.bench = BENCH
    if backend == "sim":
        adapter = robot_io.MuJoCoIO(camera, body, args)
    else:
        adapter = robot_io.PrometheusIO(camera, body, args)
    folder = tmp_path / backend
    folder.mkdir()
    return real.Station(adapter, robot_io.controller_settings(args), folder)


def test_identical_observations_drive_identical_policy_and_plan(
    tmp_path, observations, policy, monkeypatch, pickup_reply
):
    # Replay into the Jetson adapter using the same intrinsics, without connecting.
    camera_file = tmp_path / "camera.json"
    camera_file.write_text(json.dumps(sim_camera.CALIBRATION))
    monkeypatch.setattr(real_config, "camera_path", lambda args, sensor: camera_file)
    pickup_reply["commands"][1]["seconds"] = 1.08
    for name in ("sim", "real"):
        app = make_station(tmp_path, name, observations)
        policy.extend([AGAIN, pickup_reply])
        app.command("/api/plan-pickup")
        app.process()
        snapshot = app.snapshot()
        assert snapshot["backend"] == name and snapshot["observation_count"] == 2
        assert snapshot["phase"] == "preview", snapshot["message"]
        assert app.plan and app.plan.shadow and not snapshot["challenge"]
        assert snapshot["primitives"] == pickup_reply["commands"]
        assert [c.as_dict() for c in app.plan.primitives] == snapshot["primitives"]
        with pytest.raises(RuntimeError):
            app.command("/api/start", "forged")
        np.testing.assert_allclose(snapshot["target"]["xy_m"], [0.300, -0.155], atol=0.002)
        assert not policy
    for filename in ("policy-request.json", "policy-prompt.txt", "plan.json"):

        def read(backend):
            return (tmp_path / backend / "capture-02" / filename).read_bytes()

        assert read("real") == read("sim")
    data = json.loads((tmp_path / "sim/capture-02/policy-request.json").read_text())
    assert len(data["right_dex3"]["pad_mean_absolute_kpa"]) == 9 and data["observation"] == 2
    plan = json.loads((tmp_path / "sim/capture-02/plan.json").read_text())
    assert plan["primitives"] == pickup_reply["commands"]


@pytest.mark.parametrize(
    "reply, count",
    [
        (AGAIN, 3),
        ({"decision": "stop", "commands": []}, 1),
        ({"decision": "plan", "commands": [], "motors": [0]}, 1),
    ],
)
def test_no_execution_on_stop_or_unbounded_reply(tmp_path, observations, policy, reply, count):
    app = make_station(tmp_path, "sim", observations)
    policy.extend([reply] * count)
    app.command("/api/plan-pickup")
    app.process()
    assert not policy and not app.plan and not app.info["challenge"]
    assert app.info["observation_count"] == count
    assert app.info["phase"] == "preview"
    assert (
        "observation limit" in app.info["message"]
        if reply == AGAIN
        else "GPT" in app.info["message"] or "Unexpected" in app.info["message"]
    )


def test_invalid_last_primitive_prevents_all_planning(
    tmp_path, observations, policy, pickup_reply, monkeypatch
):
    app = make_station(tmp_path, "sim", observations)
    monkeypatch.setattr(real, "MugPlan", forbidden)
    pickup_reply["commands"][-1]["seconds"] = 10
    policy.append(pickup_reply)
    app.command("/api/plan-pickup")
    app.process()
    assert not policy and not app.plan and not app.info["challenge"]
    assert "Unapproved hold" in app.info["message"]
    assert not (tmp_path / "sim/capture-01/plan.json").exists()


def test_review_needs_a_distinct_image_during_the_hold(tmp_path, observations, monkeypatch):
    import pickup_review

    frames, state = observations
    review = PickupReview(tmp_path, frames[0], state)
    hold = replace(frames[1], timestamp=100, received=1)
    review.sample("hold", hold, state, [3, 3])
    final = replace(frames[2], timestamp=101, received=2)
    queue = iter([hold, final])
    camera = SimpleNamespace(latest=lambda: next(queue))
    clock = SimpleNamespace(time=lambda: 100.5, monotonic=lambda: 1.5)
    monkeypatch.setattr(pickup_review, "time", clock)
    assert review.final_frame(camera, Event()) is final

    stop = Event()
    stop.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        review.final_frame(camera, stop)

    clock.monotonic = iter([1.5, 1.6, 2.0]).__next__
    with pytest.raises(ValueError, match="No new head image"):
        review.final_frame(SimpleNamespace(latest=lambda: hold), Event())


def test_review_cannot_return_motion(tmp_path, observations, policy):
    frames, state = observations
    review = PickupReview(tmp_path, frames[0], state)
    for index, stage in enumerate(("close", "hold", "final"), start=1):
        review.sample(stage, frames[index], state, [3.0, 4.0])
    result = {"outcome": "uncertain", "reason": "Hand occlusion."}
    policy.extend([result, dict(result, command="lift_mug")])
    assert review.assess(Event()) == result
    samples = json.loads((tmp_path / "review-observations.json").read_text())
    assert set(samples) == {"before", "close", "hold", "final"}
    assert "lowering" not in (tmp_path / "review-prompt.txt").read_text()
    with pytest.raises(ValueError, match="assessment"):
        review.assess(Event())
    stop = Event()
    stop.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        review.assess(stop)


@pytest.mark.parametrize(
    "decision",
    [{"decision": "continue"}, {"decision": "stop"}, {"decision": "continue", "targets": [0]}, {}],
)
def test_approach_vote_is_strict_and_nonblocking(tmp_path, observations, policy, decision):
    from approach_check import ApproachCheck

    frames, state = observations
    target = dict(uv=[498, 283], xyz_m=[0.300, -0.155, 0.141], support=1, confidence=0.99)
    policy.append(decision)
    gate = ApproachCheck(tmp_path, target)
    gate.start()
    try:
        gate.check(closing=False)
        with pytest.raises(RuntimeError, match="before finger closure"):
            gate.check(closing=True)
        frame = replace(frames[0], received=time.monotonic())
        gate.submit(frame, state)
        assert gate.done.wait(2)
        assert not policy
        if decision == {"decision": "continue"}:
            gate.check(closing=True)
            gate.observation = (replace(frame, received=frame.received - 20), state)
            with pytest.raises(RuntimeError, match="expired"):
                gate.check(closing=True)
        else:
            with pytest.raises(RuntimeError, match="approach"):
                gate.check(closing=True)
    finally:
        gate.cancel()
        gate.worker.join(1)
    with pytest.raises(RuntimeError, match="cancelled"):
        gate.check(closing=True)


def test_independent_pose_timing_preserves_the_waypoints_and_limits(observations, pickup_reply):
    from real_motion import MugPlan

    _, state = observations

    def make():
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        return MugPlan(state, (0.300, -0.155), BENCH, primitives=commands)

    normal = make()
    pickup_reply["commands"][0]["seconds"] = 0.99
    pickup_reply["commands"][2]["seconds"] = 1.08
    careful = make()
    for a, b, factor in zip(normal.segments, careful.segments, (1.1, 1, 1.2, 1, 1, 1), strict=True):
        np.testing.assert_array_equal(a.samples, b.samples)
        assert b.duration == pytest.approx(a.duration * factor)


def test_primitives_follow_the_measured_tilt_and_original_grip(observations, pickup_reply):
    from engine import CLOSE, OPEN
    from real_motion import MugPlan

    state = replace(observations[1], rpy=np.array([0.02, -0.015, 0.0]))
    commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
    plan = MugPlan(state, (0.300, -0.155), BENCH, primitives=commands, table_offset_mm=58)
    normal = plan.table_basis[:, 2]
    assert abs(normal[0]) > 0.01 and abs(normal[1]) > 0.01
    rim = plan.table_point + [0, 0, BENCH.mug_height_m / normal[2]]
    base = rim - BENCH.mug_height_m * normal
    # Compare FK with the station's original geometry, including the 57 mm
    # grasp height for a 70 mm mug and the 55 mm shift along the table normal.
    offsets_mm = [
        (-110, -111, 157),
        (-110, -101, 83),
        (-110, -53, 57),
        (-110, -53, 57),
        (-110, -53, 112),
        (-110, -53, 112),
    ]
    for segment, offset in zip(plan.segments, offsets_mm, strict=True):
        plan.model.q[29:43] = segment.samples[-1]
        p, rotation = plan.model.pose("right")
        np.testing.assert_allclose(plan.table_basis.T @ (p - base) * 1000, offset, atol=1)
        np.testing.assert_allclose(rotation, plan.table_basis, atol=0.01)
        expected = OPEN if segment.kind == "reach" else 0.77 * CLOSE
        np.testing.assert_allclose(segment.samples[-1, 7:], expected, atol=1e-12)


def test_simulated_stop_only_session_waits_for_fresh_ack():
    with session_limits({"bridge": {"stop_ack_s": 0.02}}):
        with SimBody(panic_only=True) as body:
            with body.lock:
                body.sensors.silent.add("panic")
            body.request_stop()
            assert not body.armed and not body.stop()
            with body.lock:
                body.sensors.silent.remove("panic")
            assert body._ack.wait(1) and body.stop()
            assert body.telemetry().panic and not body.armed
