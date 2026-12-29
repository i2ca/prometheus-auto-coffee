"""Run the production servo loop against MuJoCo. No camera renderer or robot."""

import numpy as np
import pytest

import real_motion
from engine import OPEN, mj
from pickup_primitives import parse_pickup
from real_motion import DEX, RIGHT, MugPlan, run_trial
from sim_body import BENCH, DEFAULT_XY, SimBody


class Clock:
    """Advance only the controller's clock. Physics still runs at 500 Hz."""

    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_shadow_reads_do_not_drive_or_change_the_body():
    with SimBody() as body:
        initial = body.read()
        assert initial.ready and not body.stop_connected
        assert initial.q.shape == initial.dq.shape == (43,)
        assert initial.pressure.shape == (9, 12)
        initial.q[:] = 1
        initial.pressure[:] = 1
        state = body.read()
        assert state.hand_time == initial.hand_time
        np.testing.assert_array_equal(state.q, body.sim.d.qpos[:43])
        np.testing.assert_allclose(state.q[DEX], OPEN, atol=1e-6)
        assert state.pressure[0, 0] > 50_000
        with pytest.raises(RuntimeError, match="Read-only"):
            body.arm()
        with pytest.raises(RuntimeError):
            body.send(state.q[RIGHT], OPEN)
        with pytest.raises(RuntimeError):
            body.request_stop()
        assert not body.armed
        # The base IMU is independent of the waist, even with a tilted pelvis.
        body.sim.m.body("pelvis").quat[:] = [np.cos(0.02), np.sin(0.02), 0, 0]
        body.sim.d.qpos[12:15] = [0.05, 0.02, 0.01]
        mj.mj_forward(body.sim.m, body.sim.d)
        np.testing.assert_allclose(body.read().rpy, [0.04, 0, 0], atol=1e-10)
    with pytest.raises(RuntimeError, match="closed"):
        body.read()


@pytest.mark.parametrize("operator_stop", [False, True])
def test_operator_stop_and_rejection_latch_without_sending(operator_stop):
    with SimBody(writable=True) as body:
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
        assert body.telemetry().hand_time == state.hand_time
        assert body.stop()


def test_real_controller_lifts_a_free_mug_with_measured_contact(monkeypatch, pickup_reply):
    monkeypatch.setattr(real_motion, "time", Clock())
    # Give the planner a slightly noisy observation of a non-default placement.
    with SimBody((0.310, -0.170), writable=True) as body:
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        plan = MugPlan(body.read(), (0.309, -0.169), BENCH, primitives=commands)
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
        assert body.telemetry().panic and mug.xpos[2] - start[2] > 0.04


def test_empty_grasp_cannot_generate_artificial_tactile_feedback(monkeypatch, pickup_reply):
    monkeypatch.setattr(real_motion, "time", Clock())
    # The target is empty, with the mug untouched on the opposite side.
    with SimBody((0.4, 0.2), writable=True) as body:
        initial = body.read()
        commands = parse_pickup(pickup_reply["commands"], BENCH.mug_diameter_m)
        plan = MugPlan(initial, DEFAULT_XY, BENCH, primitives=commands)
        with pytest.raises(RuntimeError, match="Lift cancelled"):
            run_trial(plan, body, lambda: None, lambda **info: None)
        np.testing.assert_array_equal(initial.pressure, body.read().pressure)
        assert body.stop()


@pytest.mark.parametrize("veto", [False, True])
def test_station_with_recorded_astra_answers(tmp_path, monkeypatch, veto, pickup_reply):
    """Replay archived perception and guide with an offline primitive proposal."""
    import json
    from pathlib import Path

    import gpt_cli
    import head_vision
    import real
    import robot_io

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
    monkeypatch.setattr(head_vision, "codex", lambda *a: reply("reply.json"))
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(gpt_cli, "codex", decide)
    flags = "--pickup --sim --execute --guide --review --level-table --cup .310 -.170"
    args = real.parse(flags.split())
    with robot_io.open_robot(args, tmp_path) as robot:
        app = real.Station(robot, args, tmp_path)
        app.command("/api/plan-pickup")
        app.process()
        assert app.info["phase"] == "ready", app.info["message"]
        token = app.info["challenge"]
        assert not robot.body.armed
        # A challenge cannot approve a proposal that changed since preflight.
        proposed = app.info["primitives"]
        app.info["primitives"] = proposed[:-1]
        with pytest.raises(RuntimeError, match="No approved"):
            app.command("/api/start", token, measured_mm=58)
        assert not robot.body.armed and app.jobs.empty()
        app.info["primitives"] = proposed
        app.command("/api/start", token, measured_mm=58)
        app.command("/api/heartbeat", token)

        class OperatorClock(Clock):
            def sleep(self, seconds):
                super().sleep(seconds)
                app.command("/api/heartbeat", token)

        monkeypatch.setattr(real_motion, "time", OperatorClock())
        app.process()
        assert robot.body.telemetry().panic and not app.info["challenge"]
        assert app.info["phase"] == ("stopped" if veto else "finished"), app.info["message"]
        if veto:
            assert "Astra stopped" in app.info["message"]
        else:
            assert app.info["astra_review"] == review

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
            assert 40 < metrics["final_displacement_mm"][2] <= metrics["peak_lift_mm"]
