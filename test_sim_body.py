"""Run the production servo loop against MuJoCo, without physical I/O."""

import numpy as np
import pytest

import real_motion
from engine import OPEN, mj
from pickup_primitives import parse_pickup
from real_motion import DEX, REST_LEFT, REST_RIGHT, RIGHT, MugPlan, right_pose, run_trial
from robot_limits import limits
from sim_body import BENCH, DEFAULT_XY, SimBody


class Clock:
    """Advance the controller and plant together. Physics still runs at 500 Hz."""

    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_shadow_reads_are_independent_sensor_snapshots():
    with SimBody() as body:
        initial = body.read()
        assert initial.ready and not body.stop_connected
        assert right_pose(initial) == "rest"
        np.testing.assert_array_equal(body.sim.q[15:22], REST_LEFT)
        np.testing.assert_array_equal(body.sim.q[RIGHT], REST_RIGHT)
        np.testing.assert_array_equal(body.sim.q[22:29], -OPEN)
        np.testing.assert_array_equal(body.sim.q[DEX], OPEN)
        assert initial.q.shape == initial.dq.shape == (43,)
        assert initial.pressure.shape == (9, 12)
        initial.q[:] = 1
        initial.pressure[:] = 1
        with body.lock:
            state = body.read()
            assert state.hand_time >= initial.hand_time
            np.testing.assert_array_equal(state.q[:22], body.sim.d.qpos[:22])
            np.testing.assert_array_equal(state.q[22:29], np.zeros(7))
            np.testing.assert_array_equal(state.q[29:], body.sim.d.qpos[29:43])
        # Finger angles settle under gravity with no feedforward torque.
        np.testing.assert_allclose(state.q[DEX], OPEN, atol=0.001)
        assert state.pressure[0, 0] > 50_000
        with pytest.raises(RuntimeError, match="Read-only"):
            body.arm()
        with pytest.raises(RuntimeError):
            body.send(state.q[RIGHT], OPEN)
        with pytest.raises(RuntimeError):
            body.request_stop()
        assert not body.armed
        # The base IMU is independent of the waist, even with a tilted pelvis.
        with body.lock:
            body.sim.m.body("pelvis").quat[:] = [np.cos(0.02), np.sin(0.02), 0, 0]
            body.sim.d.qpos[12:15] = [0.05, 0.02, 0.01]
            mj.mj_forward(body.sim.m, body.sim.d)
            # A direct fixture change is visible on the next sensor tick.
            body._step()
        np.testing.assert_allclose(body.read().rpy, [0.04, 0, 0], atol=1e-10)
    with pytest.raises(RuntimeError, match="closed"):
        body.read()


def test_empty_open_hands_clear_hips_and_table_at_startup():
    with SimBody() as body, body.lock:
        m, d = body.sim.m, body.sim.d
        names = [m.body(i).name for i in m.geom_bodyid]
        for side in ("left", "right"):
            hands = [i for i, name in enumerate(names)
                     if m.geom_contype[i] and name.startswith(f"{side}_hand_")]
            obstacles = [i for i, name in enumerate(names)
                         if m.geom_contype[i] and (name == "mesa" or name.startswith(f"{side}_hip_"))]
            assert hands and obstacles
            for hand in hands:
                for obstacle in obstacles:
                    gap = mj.mj_geomDistance(m, d, hand, obstacle, 0.5, None)
                    assert gap >= limits.workspace.measured_clearance_m


@pytest.mark.parametrize("operator_stop", [False, True])
def test_operator_stop_and_rejection_latch_without_sending(operator_stop):
    with SimBody(writable=True, clock=Clock()) as body:
        before = body.sim.q.copy()
        state = body.arm()
        assert body.stop_connected
        if operator_stop:
            body.request_stop()
        else:
            with pytest.raises(RuntimeError, match="limits"):
                body.send(state.q[RIGHT], np.full(7, 20.0))
        assert body.telemetry().panic and not body.stop_connected
        with pytest.raises(RuntimeError):
            body.send(state.q[RIGHT], OPEN)
        # The panel has no previous command to replace before a first send.
        np.testing.assert_array_equal(body.sim.q, before)
        assert body.stop()


@pytest.mark.usefixtures("initial_arm_fixture")
def test_real_controller_lifts_a_free_mug_with_measured_contact(monkeypatch, pickup_reply):
    monkeypatch.setattr(real_motion, "time", Clock())
    # Give the planner a slightly noisy observation of a non-default placement.
    with SimBody((0.260, -0.065), writable=True, clock=real_motion.time) as body:
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        plan = MugPlan(body.read(), (0.259, -0.064), BENCH, primitives=commands)
        m, d = body.sim.m, body.sim.d
        assert m.joint("copo_livre").type[0] == mj.mjtJoint.mjJNT_FREE
        mug = d.body("copo")
        start = mug.xpos.copy()
        held = []

        def report(**info):
            assert d.actuator_force[20] == 0
            if info["step"] == plan.segments[-1].label:
                held.append((mug.xpos[2] - start[2], min(info["contact_kpa"])))

        run_trial(plan, body, lambda: None, report)
        assert len(held) >= 40
        assert all(0.04 < lift < 0.06 and contact >= BENCH.contact_kpa for lift, contact in held)
        assert plan.segments[-1].kind == "hold"
        assert 0.04 < mug.xpos[2] - start[2] < 0.06
        assert np.linalg.norm(mug.xpos[:2] - start[:2]) < 0.015
        assert body.stop()
        assert body.telemetry().panic


@pytest.mark.usefixtures("initial_arm_fixture")
def test_empty_grasp_cannot_generate_artificial_tactile_feedback(monkeypatch, pickup_reply):
    monkeypatch.setattr(real_motion, "time", Clock())
    # The target is empty, with the mug untouched on the opposite side.
    with SimBody((0.4, 0.2), writable=True, clock=real_motion.time) as body:
        initial = body.read()
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        plan = MugPlan(initial, DEFAULT_XY, BENCH, primitives=commands)
        with pytest.raises(RuntimeError, match="Lift cancelled"):
            run_trial(plan, body, lambda: None, lambda **info: None)
        np.testing.assert_array_equal(initial.pressure, body.read().pressure)
        assert body.stop()


@pytest.mark.parametrize(
    "veto, xy, seed",
    [
        (False, [0.310, -0.170], None),
        (True, [0.310, -0.170], None),
        # Offline pixel proposals for mugs beyond the former X and Y bounds.
        (False, [0.255, -0.185], (545, 324)),
        (False, [0.310, -0.105], (444, 275)),
    ],
)
@pytest.mark.usefixtures("initial_arm_fixture")
def test_station_with_recorded_astra_answers(tmp_path, monkeypatch, veto, xy, seed, pickup_reply):
    """Check the full RGB-D and motion path with offline model replies."""
    import json
    from functools import partial
    from pathlib import Path

    import cli_config
    import gpt_cli
    import head_vision
    import real
    import robot_io
    import sim_body

    demo = Path(__file__).parent / "demo" / "pickup"

    def reply(name):
        return json.loads((demo / name).read_text())

    calls = []
    # The archived demo returned to the table. This trial ends at the raised hold.
    review = {"outcome": "lift_observed", "reason": "The visible mug remains above the table."}

    def decide(cli, image, *args, **kwargs):
        calls.append(image.name)
        if image.name == "approach.png" and veto:
            return {"decision": "stop"}
        if image.name == "review.png":
            return review
        if image.name == "head.png":
            # The archive predates the numeric protocol. Only this test supplies
            # a replacement proposal. The station rejects the archived policy.
            return pickup_reply
        assert image.name == "approach.png"
        return reply("approach-reply.json")

    def forbidden(*args, **kwargs):
        pytest.fail("No physical I/O allowed")

    monkeypatch.setattr(robot_io, "Bridge", forbidden)
    monkeypatch.setattr(robot_io, "RealCamera", forbidden)
    monkeypatch.setattr(head_vision, "resolve_codex", lambda: "offline")
    detection = reply("reply.json")
    if seed is not None:
        detection["mug"].update(u=seed[0], v=seed[1])
    monkeypatch.setattr(head_vision, "codex", lambda *a, **kwargs: detection)
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(gpt_cli, "codex", decide)
    opts = cli_config.DEFAULTS | {
        "supervision": cli_config.DEFAULTS["supervision"] | {"guide": True, "review": True},
        # These recorded pickup trials put the mug in the right-side kettle
        # approach. Keep the kettle clear of the isolated pickup workspace.
        "scene": cli_config.SCENE | {"cup": xy, "kettle": [0.565, -0.245]},
    }
    args = robot_io.settings(opts, execute=True)

    class OperatorClock(Clock):
        def sleep(self, seconds):
            super().sleep(seconds)
            app.command("/api/heartbeat", token)

    clock = OperatorClock()
    monkeypatch.setattr(sim_body, "SimBody", partial(SimBody, clock=clock))
    with robot_io.open_robot(args, tmp_path) as robot:
        app = real.Station(robot, args, tmp_path)
        app.command("/api/plan-pickup")
        app.process()
        assert app.info["phase"] == "ready", app.info["message"]
        assert app.info["level_table"] and "configured_mm" not in app.info["depth_check"]
        surface = app.info["depth_check"]["surface"]
        assert app.info["target"]["table_offset_mm"] == pytest.approx(1000 * surface["offset_m"])
        assert app.info["target"]["table_z_m"] == pytest.approx(surface["level_z_m"])
        np.testing.assert_allclose(app.info["target"]["xy_m"], xy, atol=0.002)
        token = app.info["challenge"]
        assert not robot.body.armed
        reference = app.initial_table_offset_mm
        for invalid in (None, 20):
            app.initial_table_offset_mm = invalid
            with pytest.raises(RuntimeError, match="table offset|Table estimates"):
                app.command("/api/start", token)
        app.initial_table_offset_mm = reference
        assert not robot.body.armed and app.jobs.empty()
        # A challenge cannot approve a proposal that changed since preflight.
        proposed = app.info["primitives"]
        app.info["primitives"] = proposed[:-1]
        with pytest.raises(RuntimeError, match="No approved"):
            app.command("/api/start", token)
        assert not robot.body.armed and app.jobs.empty()
        app.info["primitives"] = proposed
        app.command("/api/start", token)
        app.command("/api/heartbeat", token)

        monkeypatch.setattr(real_motion, "time", clock)
        app.process()
        try:
            if veto:
                assert app.info["phase"] == "stopped" and not app.info["challenge"]
                assert "Astra stopped" in app.info["message"]
            else:
                assert app.info["phase"] == "holding", app.info["message"]
                assert app.info["holding"] and app.info["challenge"] == token
                assert app.info["astra_review"] == review
                assert app.servo.is_alive() and not robot.body.telemetry().panic
                app.command("/api/heartbeat", token)
                app.command("/api/stop")
        finally:
            app.close_motion()
        assert app.confirm_latch() and robot.body.telemetry().panic
        assert not app.info["holding"] and not app.info["challenge"]

    assert calls == ["head.png", "approach.png"] + ([] if veto else ["review.png"])
    metrics = json.loads((tmp_path / "simulation-metrics.json").read_text())
    with np.load(tmp_path / "motion.npz") as log:
        samples = len(log["elapsed_s"])
        assert log["q_rad"].shape == (samples, 43)
        assert log["requested_right_rad"].shape == (samples, 14)
        if veto:
            assert set(log["phase"]) == {"reach"}
            assert metrics["peak_lift_mm"] < 1
        else:
            assert log["phase"][-1] == "hold" and "lower" not in log["phase"]
            # The v3 stop holds measured finger angles. Gravity can then cause slip.
            assert 40 < metrics["last_controlled_displacement_mm"][2] <= metrics["peak_lift_mm"]
