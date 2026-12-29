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


def test_console_accepts_challenge_after_automatic_height_measurement(
    tmp_path, initial_arm_fixture, monkeypatch
):
    from task_machine import TASKS
    from workflow import Workflow

    monkeypatch.setattr(gpt_cli, "codex", forbidden)
    monkeypatch.setattr(robot_io, "Bridge", forbidden)
    args = robot_io.settings(DEFAULTS, execute=True)
    with robot_io.open_robot(args) as robot:
        app = Workflow(robot, robot_io.controller_settings(args), tmp_path, TASKS[:1])
        assert app.snapshot()["init_token"] is None
        app._refresh_height()
        state = app.snapshot()
        assert state["init_token"], state["init_block"]
        assert "height_range_mm" not in state
        assert not robot.body.armed and not robot.body.pose_active
        app.command("/api/init-tasks", state["init_token"])
        assert app.started.is_set()
        assert app.initial_table_offset_mm == pytest.approx(58, abs=1)
        assert not robot.body.armed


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


def make_station(tmp_path, backend, observations, *, bench=BENCH):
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
    args.bench = bench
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
    # A different profile height must change neither the policy input nor the plan.
    for name, bench in (("sim", BENCH), ("real", replace(BENCH, table_z_m=0.0))):
        app = make_station(tmp_path, name, observations, bench=bench)
        policy.extend([AGAIN, pickup_reply])
        app.command("/api/plan-pickup")
        app.process()
        snapshot = app.snapshot()
        assert snapshot["backend"] == name and snapshot["observation_count"] == 2
        assert snapshot["phase"] == "preview", snapshot["message"]
        assert app.plan and app.plan.shadow and not snapshot["challenge"]
        assert app.plan.bench.table_z_m == pytest.approx(BENCH.table_z_m, abs=0.002)
        assert snapshot["target"]["table_offset_mm"] == pytest.approx(58, abs=2)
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


def test_failed_table_estimate_keeps_only_pixels(tmp_path, observations, policy, monkeypatch):
    app = make_station(tmp_path, "sim", observations)

    def unavailable(*args):
        raise ValueError("No dominant tabletop")

    monkeypatch.setattr(real, "estimate_table", unavailable)
    monkeypatch.setattr(real, "depth_rim", forbidden)
    monkeypatch.setattr(real.real_policy, "request_pickup", forbidden)
    app.command("/api/plan-pickup")
    app.process()
    assert app.info["phase"] == "preview"
    assert "No dominant tabletop" in app.info["message"]
    assert set(app.info["target"]) == {"uv", "confidence"}
    assert app.plan is None and not app.info["challenge"]


def _execution_for_planning(tmp_path, observations):
    """Synthetic camera and telemetry only. The command port fails the test if used."""
    frames, state = observations
    state = replace(state, thermal=replace(state.thermal, expires=time.monotonic() + 60))
    app = make_station(tmp_path, "sim", (frames, state))
    app.execute = True
    return app


def test_ambiguous_rim_retries_full_localization_before_motion(
    tmp_path, observations, policy, pickup_reply, monkeypatch
):
    app = _execution_for_planning(tmp_path, observations)
    original = real.refine
    images = []

    def ambiguous_once(rgb, *args, **kwargs):
        images.append(rgb)
        if len(images) == 1:
            raise real.AmbiguousRim("Ambiguous rim alignment. Gap 0.015 (minimum 0.04)")
        return original(rgb, *args, **kwargs)

    monkeypatch.setattr(real, "refine", ambiguous_once)
    policy.append(pickup_reply)
    app.plan_pickup()
    assert not policy and app.info["phase"] == "ready"
    assert app.info["observation_count"] == app.attempt == 2
    assert images[0] is not images[1]
    first, second = (app.directory / f"capture-{i:02d}" for i in (1, 2))
    issue = json.loads((first / "rim-rejection.json").read_text())
    assert "Gap 0.015" in issue["error"]
    assert not (first / "policy-request.json").exists()
    assert json.loads((second / "observation.json").read_text())["timestamp"] > issue["timestamp"]
    assert json.loads((second / "policy-request.json").read_text())["observation"] == 2
    retry = next(e["message"] for e in app.info["events"] if "Retrying" in e["message"])
    assert "1/3 rejected" in retry and "2/3, limits.vision.max_observations" in retry
    assert not app.bridge.armed and not app.finished


def test_astra_and_local_fit_share_one_budget(tmp_path, observations, policy, monkeypatch):
    app = _execution_for_planning(tmp_path, observations)
    original = real.refine

    def weak_on_retry(*args, **kwargs):
        if app.attempt > 1:
            raise real.WeakRimEdges("Weak rim edges")
        return original(*args, **kwargs)

    monkeypatch.setattr(real, "refine", weak_on_retry)
    policy.append(AGAIN)
    with session_limits({"vision": {"max_observations": 2}}):
        with pytest.raises(RuntimeError, match=r"(?s)Weak rim edges.*observation limit reached \(2/2,"):
            app.plan_pickup()
    assert not policy and app.attempt == 2
    assert not app.plan and not app.info["challenge"] and not app.bridge.armed


def test_transient_depth_rejection_gets_a_fresh_frame_before_planning(
    tmp_path, observations, policy, pickup_reply, monkeypatch
):
    app = _execution_for_planning(tmp_path, observations)
    original = real.depth_rim
    frames = []

    def weak_wall_once(frame, *args, **kwargs):
        frames.append(frame)
        if len(frames) == 1:
            with session_limits({"depth": {"min_occupied_bins": 19}}):
                return original(frame, *args, **kwargs)
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(real, "depth_rim", weak_wall_once)
    policy.append(pickup_reply)
    app.plan_pickup()
    assert app.info["phase"] == "ready" and app.attempt == 2
    assert frames[0].timestamp < frames[1].timestamp
    assert frames[0].depth_png != frames[1].depth_png
    assert not (app.directory / "capture-01/policy-request.json").exists()
    assert not policy and not app.bridge.armed


def test_last_planning_recheck_discards_rejected_path(tmp_path, observations, policy, pickup_reply, monkeypatch):
    app = _execution_for_planning(tmp_path, observations)
    original = real.refine

    def reject_plan(*args, **kwargs):
        if app.plan is not None:
            raise real.AmbiguousRim("Ambiguous rim alignment")
        return original(*args, **kwargs)

    monkeypatch.setattr(real, "refine", reject_plan)
    policy.append(pickup_reply)
    with session_limits({"vision": {"max_observations": 1}}):
        with pytest.raises(RuntimeError, match="observation limit reached"):
            app.plan_pickup()
    assert not policy and app.attempt == 1
    assert app.plan is app.plan_sensor is app.info["primitives"] is None
    assert not app.info["challenge"] and not app.bridge.armed
    assert json.loads((app.directory / "capture-01/rim-rejection.json").read_text())["recheck"]


@pytest.mark.parametrize("problem", ["rgb", "depth", "stop", "heartbeat", "interlock"])
def test_retry_requires_fresh_rgbd_and_live_supervision(tmp_path, observations, problem):
    app = _execution_for_planning(tmp_path, observations)
    frames, _ = observations
    app.reference_frame, app._last_fit_frame = frames[:2]
    stale = app._last_fit_frame
    sample = replace(frames[2], timestamp=stale.timestamp + 1)
    if problem == "rgb":
        sample = replace(sample, timestamp=stale.timestamp)
    elif problem == "depth":
        sample = replace(sample, depth_png=stale.depth_png)
    elif problem == "stop":
        app.cancelled.set()
    elif problem == "heartbeat":
        app.info.update(running=True)
        app.lease_until = 0
    elif problem == "interlock":
        app.bridge.read = lambda: SimpleNamespace(ready=False)
    app.camera.latest = lambda: sample
    reason = {"rgb": "head image", "depth": "depth image", "stop": "cancelled",
              "heartbeat": "heartbeat", "interlock": "interlock"}
    with session_limits({"station": {"new_image_timeout_s": 0.01, "new_depth_timeout_s": 0.01}}):
        with pytest.raises(RuntimeError, match=reason[problem]):
            app._new_pickup_observation()
    assert not app.plan and not app.bridge.armed


@pytest.mark.parametrize("recheck", [False, True])
def test_wall_rejection_saves_the_failing_frame_before_any_motion(
    tmp_path, observations, policy, monkeypatch, recheck
):
    app = make_station(tmp_path, "sim", observations)
    monkeypatch.setattr(real.real_policy, "request_pickup", forbidden)
    original = real.depth_rim
    calls = 0

    def check(*args, **kwargs):
        nonlocal calls
        calls += 1
        if recheck and calls == 1:
            return original(*args, **kwargs)
        with session_limits({"depth": {"min_occupied_bins": 19}}):
            return original(*args, **kwargs)

    monkeypatch.setattr(real, "depth_rim", check)
    app.execute = True
    with pytest.raises(real.WallFitError if recheck else ValueError, match="limits.depth.min_occupied_bins"):
        app.locate(plan_pickup=recheck)
    folder = tmp_path / "sim/capture-01"
    initial = json.loads((folder / "depth-check.json").read_text())
    if recheck:
        assert initial["wall_fit"]["failed_limits"] == [] and "error" not in initial
        saved = json.loads((folder / "depth-recheck.json").read_text())
        assert saved["timestamp"] > app.reference_frame.timestamp
    else:
        saved = initial
    assert saved == app.info["depth_check"]
    assert saved["wall_fit"]["failed_limits"] == ["limits.depth.min_occupied_bins"]
    assert "limits.depth.min_occupied_bins" in saved["error"]
    assert not app.plan and not app.info["challenge"] and not app.bridge.armed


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
        (-110, -121, 83),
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
