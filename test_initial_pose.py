"""Offline posture controls, geometry, watchdog and handoff tests."""

import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pose_motion
import real
from cli_config import DEFAULTS
from engine import OPEN, mj
from initial_pose import _arms_settled
from pose_motion import ARMS, PosePlan
from real_motion import (
    INITIAL_LEFT,
    INITIAL_RIGHT,
    PERIOD,
    REST_LEFT,
    REST_RIGHT,
    RIGHT,
    right_pose,
)
from robot_io import MuJoCoIO, PrometheusIO, controller_settings, settings
from robot_limits import limits
from sim_body import BENCH, SimBody
from sim_camera import SimCamera, projector


@pytest.fixture(scope="module")
def observation():
    with SimBody() as body, SimCamera(body) as camera:
        return camera.latest(), body.read()


def station_at_rest(directory, observation, *, physical=False, poses=True):
    args = settings(
        DEFAULTS
        | {
            "real_robot": physical,
            "list-stages": True,
            "enable-poses": poses,
        },
        execute=False,
    )
    args.bench = BENCH
    frame, sensor = observation
    state = SimpleNamespace(**vars(sensor), ready=True)
    state.q = sensor.q.copy()
    state.dq = np.zeros_like(sensor.dq)
    camera = SimpleNamespace(
        latest=Mock(
            side_effect=lambda: replace(frame, timestamp=time.time(), received=time.monotonic())
        ),
        status=lambda: dict(ok=True, sensor="D435i"),
    )
    bridge = SimpleNamespace(
        read=lambda: state,
        telemetry=lambda: state,
        armed=False,
        writable=False,
        stop_connected=True,
        pose_active=False,
        begin_pose=Mock(),
        release_pose=Mock(),
        send_pose=Mock(),
        request_stop=Mock(),
        stop=Mock(return_value=True),
    )
    robot = (PrometheusIO if physical else MuJoCoIO)(camera, bridge, args)
    robot.projector = projector
    robot.planning_issues = lambda *a, **kw: []
    return real.Station(robot, controller_settings(args), directory)


@pytest.mark.parametrize("physical", [True, False])
def test_pose_requires_explicit_session(tmp_path, observation, physical):
    station = station_at_rest(tmp_path, observation, physical=physical, poses=False)
    assert station.snapshot()["pose_challenge"] is None
    with pytest.raises(RuntimeError):
        station.command("/api/initial-pose", "forged")
    with pytest.raises(ValueError, match="mutually exclusive"):
        settings(DEFAULTS | {"real_robot": physical, "enable-poses": True}, execute=True)


@pytest.mark.parametrize("override", ["calibration", "bench"])
def test_pose_rejects_observation_overrides(override):
    opts = DEFAULTS | {"real_robot": True, "enable-poses": True, override: "unverified"}
    with pytest.raises(ValueError, match="confirmed config/local"):
        settings(opts, execute=False)


def test_pose_reports_separate_thermal_channels(tmp_path, observation):
    station = station_at_rest(tmp_path, observation)
    state = station.bridge.read()
    state.ready = False
    state.thermal = SimpleNamespace(pairs=np.array([[55, 85], [48, 90]]))
    state.thermal_block = "Joint 13 reached the winding limit of 90 °C."
    result = station.snapshot()
    assert result["bridge"]["casing"] == {"peak": 55, "limit": 75, "warning": 60}
    assert result["bridge"]["winding"] == {"peak": 90, "limit": 90}
    assert result["bridge"]["thermal_block"] == state.thermal_block
    assert not result["pose_challenge"] and result["pose_block"]


@pytest.mark.parametrize("physical", [False, True])
def test_single_use_pose_token_and_no_implicit_pickup(tmp_path, observation, physical):
    station = station_at_rest(tmp_path, observation, physical=physical)
    token = station.snapshot()["pose_challenge"]
    assert token
    for path in ("/api/start", "/api/rest-pose", "/api/heartbeat", "/api/pose-heartbeat"):
        with pytest.raises(RuntimeError):
            station.command(path, token)
    station.command("/api/initial-pose", token)
    assert station.snapshot()["pose_lease"] == token
    with pytest.raises(RuntimeError):
        station.command("/api/initial-pose", token)
    station.command("/api/pose-heartbeat", token)
    station.presets.until = 0
    with pytest.raises(RuntimeError, match="expired"):
        station.command("/api/pose-heartbeat", token)
    station.process()
    assert station.info["phase"] == "error"
    station.bridge.begin_pose.assert_not_called()


@pytest.mark.parametrize("fault", ["thermal", "right", "left", "camera", "depth", "stop", "waist"])
def test_pose_rechecks_before_acquisition(tmp_path, observation, fault):
    station = station_at_rest(tmp_path, observation)
    token = station.snapshot()["pose_challenge"]
    station.command("/api/initial-pose", token)
    station.command("/api/pose-heartbeat", token)
    state = station.bridge.read()
    if fault == "thermal":
        state.thermal_block = "Hot winding"
    elif fault == "right":
        state.q[RIGHT] = INITIAL_RIGHT
    elif fault == "left":
        state.q[15:22] = INITIAL_LEFT
    elif fault == "camera":
        station.camera.latest.side_effect = RuntimeError("No frame")
    elif fault == "depth":
        bad = replace(station.camera.latest(), depth_png="bad")
        station.camera.latest.side_effect = lambda: bad
    elif fault == "waist":
        state.q[13] = 1.0
    else:
        station.bridge.stop_connected = False
    station.process()
    assert station.info["phase"] == "error"
    station.bridge.begin_pose.assert_not_called()
    station.bridge.send_pose.assert_not_called()


def test_preflight_names_contact_meshes_at_measured_start(observation, monkeypatch):
    _, state = observation
    plan = PosePlan(state, "initial", BENCH)
    model = plan.model.m

    def collision_geom(name):
        mesh = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MESH, name)
        assert mesh >= 0
        return next(g for g in plan.geoms if model.geom_dataid[g] == mesh)

    # Inject a contact without depending on a particular physical hand configuration.
    pair = [collision_geom("right_hand_palm_link"), collision_geom("right_hand_index_1_link")]
    contact = SimpleNamespace(geom=[pair], dist=[-0.0015])
    monkeypatch.setattr(plan.model, "d", SimpleNamespace(contact=contact))
    monkeypatch.setattr(plan, "_position", lambda q: None)
    with pytest.raises(ValueError, match="measured start") as error:
        plan.preflight(lambda: None)
    assert "right_hand_palm_link and right_hand_index_1_link" in str(error.value)
    assert "-1.50 mm" in str(error.value)


def test_arm_plan_checks_depth_and_rejects_direct_table_crossing(observation):
    frame, state = observation
    plan = PosePlan(state, "initial", replace(BENCH, table_z_m=-0.09))
    optics = projector(state.q, frame)
    with pytest.raises(ValueError, match="measured D435i"):
        plan.observe(state, frame, replace(optics, nominal_mount=True))
    with pytest.raises(ValueError, match="Missing depth"):
        plan.check(state.q, 0.01)
    plan.observe(state, frame, optics)
    m = plan.model.m
    top_z = m.body("mesa").pos[2] + m.geom_size[plan.table, 2] - plan.pelvis[2]
    assert top_z == pytest.approx(BENCH.table_z_m, abs=0.001)
    plan.preflight(lambda: None)
    q = state.q.copy()
    with pytest.raises(ValueError, match="table"):
        for t in np.linspace(0, 1, 100):
            q[ARMS] = (1 - t) * plan.middle + t * plan.legs[-1].end
            plan.check(q, limits.workspace.planned_clearance_m)
    # A surface measured along an otherwise valid trajectory prevents dispatch.
    q[ARMS] = plan.middle
    plan._position(q)
    from scipy.spatial import cKDTree

    plan.obstacles = cKDTree(plan._spheres()[0])
    with pytest.raises(ValueError, match="Depth obstruction"):
        plan.preflight(lambda: None)


def test_pose_requires_bench_and_valid_depth_plane(observation, monkeypatch):
    frame, state = observation
    with pytest.raises(ValueError, match="bench profile"):
        PosePlan(state, "initial", None)
    plan = PosePlan(state, "initial", BENCH)
    monkeypatch.setattr(
        pose_motion, "estimate_support_plane", Mock(side_effect=ValueError("No dominant tabletop"))
    )
    with pytest.raises(ValueError, match="No dominant tabletop"):
        plan.observe(state, frame, projector(state.q, frame))
    with pytest.raises(ValueError, match="Missing depth"):
        plan.preflight(lambda: None)


def test_pose_refresh_retains_plane_and_both_obstacle_projections(observation, monkeypatch):
    frame, state = observation
    optics = projector(state.q, frame)
    plan = PosePlan(state, "initial", BENCH)
    correction = Rotation.from_rotvec([0.04, -0.02, 0.0]).as_matrix()
    up = correction[:, 2]
    fit = Mock(return_value=dict(origin_z_m=0.031, up=up, correction=correction))
    monkeypatch.setattr(pose_motion, "estimate_support_plane", fit)
    depth = np.zeros((360, 640), dtype=np.uint16)
    monkeypatch.setattr(pose_motion, "_depth_mm", lambda data: depth)

    for mm in (500, 450):
        depth[180, 320] = mm
        plan.observe(state, frame, optics)
        m = plan.model.m
        top = m.body("mesa").pos + up * m.geom_size[plan.table, 2]
        assert up @ (top - plan.pelvis) == pytest.approx(0.031 * up[2])
        ray = optics.rotation @ np.linalg.solve(optics.K, [320, 240, 1]) * (mm / 1000)
        for offset in (ray, correction @ ray):
            point = plan.pelvis + optics.position + offset
            assert plan.obstacles.query(point)[0] < 1e-10
    fit.assert_called_once()
    depth[:] = 0
    with pytest.raises(ValueError, match="No usable work surface"):
        plan.observe(state, frame, optics)
    with pytest.raises(ValueError, match="Missing depth"):
        plan.check(state.q, 0.01)


def test_passive_pitch_does_not_track_a_waypoint_but_must_settle(observation):
    _, source = observation
    state = replace(source, q=source.q.copy(), dq=np.zeros_like(source.dq))
    target = source.q[ARMS].copy()
    # A small passive shift can exceed the driven-joint tolerance while
    # remaining inside the independent drift limit enforced by the bridge.
    shift = (limits.motion.arm_settle_rad + limits.motion.left_arm_drift_rad) / 2
    state.q[20] += shift
    assert _arms_settled(state, target)
    state.dq[20] = limits.posture.upper_body_speed_rad_s + 0.01
    assert not _arms_settled(state, target)
    state.dq[20] = 0
    for joint in ARMS:
        if joint != 20:
            state.q[joint] += shift
            assert not _arms_settled(state, target)
            state.q[joint] = source.q[joint]
    np.testing.assert_array_equal(target, source.q[ARMS])


def test_bilateral_round_trip_via_pelvis_without_arm_contact(observation):
    # Only this independent observer inspects ground truth. The controller
    # runs from feedback, and all intermediate joint motion uses motor effort.
    frame, state = observation
    plans = []
    opposite = state.q.copy()
    opposite[ARMS] = np.r_[INITIAL_LEFT, INITIAL_RIGHT]
    opposite[20] = state.q[20]
    for source, destination in ((state, "initial"), (replace(state, q=opposite), "rest")):
        plan = PosePlan(source, destination, BENCH)
        plan.observe(source, frame, projector(source.q, frame))
        plan.preflight(lambda: None)
        plans.append(plan)
        assert np.max(np.abs(plan.middle_palms[:, (0, 2)])) < 0.001
        assert plan.middle_palms[0, 1] > 0.3 and plan.middle_palms[1, 1] < -0.3
        for leg in plan.legs:
            assert leg.start[5] == leg.end[5] == source.q[20]
            speed = np.max(abs(leg.end - leg.start)) * 1.875 / leg.duration
            assert speed <= limits.motion.arm_speed_rad_s + 1e-10
    np.testing.assert_allclose(plans[0].legs[1].end, plans[1].legs[0].end)
    np.testing.assert_allclose(plans[0].legs[0].end, plans[1].legs[1].end)
    clock = SimpleNamespace(now=0)
    clock.monotonic = lambda: clock.now
    with SimBody(poses=True, clock=clock) as body:
        model, data = body.sim.m, body.sim.d
        geoms = {
            i
            for i, b in enumerate(model.geom_bodyid)
            if model.geom_contype[i]
            and any(part in model.body(b).name for part in ("shoulder", "elbow", "hand", "wrist"))
        }
        table = model.geom("tampo").id
        gaps, collisions = [], []

        def record(sim):
            for i, j in sim.d.contact.geom:
                if i in geoms or j in geoms:
                    collisions.append((i, j))
            if sim.steps % 10 == 0:
                gaps.append(
                    min(mj.mj_geomDistance(model, data, i, table, 0.5, None) for i in geoms)
                )

        body.begin_pose()
        body.sim.hook = record
        for plan in plans:
            for leg in plan.legs:
                for t in np.arange(0, leg.duration + 0.24, PERIOD):
                    sample = body.read()
                    plan.check(sample.q, limits.workspace.measured_clearance_m)
                    target = leg.target(t)
                    body.send_pose(target, gravity=plan.gravity(sample, target))
                    clock.now += PERIOD
                if np.array_equal(leg.end, plan.middle):
                    plan._position(body.read().q)
                    assert np.max(np.abs(plan.palms()[:, (0, 2)])) < 0.005
            assert right_pose(body.read()) == plan.destination
            assert not body.telemetry().panic and not body.armed
            np.testing.assert_allclose(body.sim.q[36:43], OPEN)
            np.testing.assert_allclose(body.sim.q[22:29], -OPEN)
        assert min(gaps) > 0.10 and not collisions
        np.testing.assert_allclose(body.sim.q[RIGHT], REST_RIGHT, atol=0.001)
        np.testing.assert_allclose(body.sim.q[15:20], REST_LEFT[:5], atol=0.001)
        body.release_pose()
        body.request_stop()
        assert body.stop()


@pytest.mark.parametrize("event", ["expired", "cancelled", "lost_camera", "failed_send"])
def test_servo_fault_latches_and_releases_without_another_packet(tmp_path, observation, event):
    station = station_at_rest(tmp_path, observation)
    controller = station.presets
    token = station.snapshot()["pose_challenge"]
    station.command("/api/initial-pose", token)
    station.command("/api/pose-heartbeat", token)
    bridge = station.bridge
    start = bridge.read()

    def acquire():
        bridge.pose_active = True
        if event == "lost_camera":
            station.camera.latest.side_effect = RuntimeError("Camera disconnected")
        if event == "expired":
            controller.until = 0
        if event == "cancelled":
            station.cancelled.set()
        return start

    bridge.begin_pose.side_effect = acquire
    bridge.send_pose.side_effect = RuntimeError("Transport error")
    target = start.q[ARMS].copy()
    path = Mock(
        start=start,
        duration=2,
        legs=[SimpleNamespace(duration=2, target=lambda t: target, end=target)],
    )
    controller.pending.put_nowait((path, station.expires))
    controller._worker(station)
    assert station.cancelled.is_set() and controller.failed
    assert station.info["phase"] == "stopped" and station.info["pose_lease"] is None
    bridge.request_stop.assert_called_once()
    bridge.release_pose.assert_called_once()
    assert bridge.send_pose.call_count == int(event == "failed_send")
    with pytest.raises((RuntimeError, InterruptedError)):
        station.command("/api/pose-heartbeat", token)
    assert station.confirm_latch()


def test_return_invalidates_accepted_plan_and_needs_its_own_command_token(tmp_path, observation):
    station = station_at_rest(tmp_path, observation)
    token = station.snapshot()["pose_challenge"]
    station.command("/api/initial-pose", token)
    station.command("/api/pose-heartbeat", token)
    station.jobs.get_nowait()
    state = station.bridge.read()
    state.q[RIGHT], state.q[15:22] = INITIAL_RIGHT, INITIAL_LEFT
    station.info.update(phase="ready", pose_holding=True, challenge="unrelated")
    station.plan = object()
    second = station.snapshot()["pose_challenge"]
    assert second and second != token
    with pytest.raises(RuntimeError):
        station.command("/api/rest-pose", token)
    station.command("/api/rest-pose", second)
    assert not station.info["pose_holding"]
    assert station.plan is None and station.info["challenge"] is None
    station.command("/api/pose-heartbeat", token)
    with pytest.raises(RuntimeError):
        station.command("/api/pose-heartbeat", second)
