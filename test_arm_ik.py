"""Shared arm clearance and inverse kinematics on detached robot models."""

from types import SimpleNamespace

import numpy as np
import pytest

from arm_geometry import ClearanceError, Separation
from arm_ik import ArmIK
from engine import ARM, mj
from pickup_primitives import parse_pickup
from real_motion import INITIAL_LEFT, INITIAL_RIGHT, BenchSetup, MugPlan, arm_kinematics
from robot_limits import limits, session_limits


def test_execution_clearance_sets_a_floor_for_ik_and_preflight(pickup_reply):
    state = SimpleNamespace(q=np.zeros(43), dq=np.zeros(43), rpy=np.array([0., 0.05, 0.]))
    state.q[ARM["right"]] = INITIAL_RIGHT
    state.q[ARM["left"]] = INITIAL_LEFT
    bench = BenchSetup(0.058, 0.083, 0.070, 1.922)
    commands = parse_pickup(pickup_reply["commands"], bench.mug_diameter_m)
    with session_limits({"workspace": {"planned_clearance_m": 0.005, "measured_clearance_m": 0.007}}):
        assert limits.workspace.preflight_clearance_m == 0.007
        plan = MugPlan(state, (0.265, -0.005), bench, primitives=commands, table_offset_mm=5.)
        q = state.q.copy()
        for segment in plan.segments:
            for sample in segment.samples:
                q[29:] = sample
                plan.check_geometry(q, limits.workspace.measured_clearance_m)
    assert limits.workspace.preflight_clearance_m == limits.workspace.planned_clearance_m == 0.012


@pytest.mark.parametrize("planning", [False, True])
def test_clearance_error_distinguishes_feedback_and_planning(planning):
    model = arm_kinematics()
    geometry = ArmIK(model, ("right",)).geometry

    def shape(body):
        return np.flatnonzero((model.m.geom_bodyid == model.m.body(body).id) & model.m.geom_contype)[0]

    pair = Separation(shape("torso_link"), shape("right_shoulder_yaw_link"), 0.006978,
                      np.zeros(6), 0.007)
    with session_limits({"workspace": {"planned_clearance_m": 0.005, "measured_clearance_m": 0.007}}):
        with pytest.raises(ClearanceError) as error:
            geometry.require_clearance([pair], planning=planning)
    detail = str(error.value)
    assert ("Planned joints" if planning else "Measured joints") in detail
    assert "limits.workspace.measured_clearance_m = 0.007 m" in detail
    assert "limits.workspace.planned_clearance_m = 0.005 m" in detail
    assert "torso_link and right_shoulder_yaw_link" in detail
    assert "Gap 6.978 mm, required 7.000 mm, short by 0.022 mm" in detail


def test_unobstructed_solution_is_unchanged():
    model = arm_kinematics()
    model.q[ARM["right"]] = INITIAL_RIGHT
    arm = ArmIK(model, ("right",))
    point, rotation = model.pose("right")
    point += [0.002, -0.001, 0.0]
    expected = model.q.copy()
    expected[ARM["right"]], _ = model.solve("right", point, rotation)
    arm.solve("right", point, rotation)
    np.testing.assert_array_equal(model.q, expected)


@pytest.mark.parametrize("side", ["left", "right"])
def test_joint_feedback_checks_both_arm_chains(side):
    model = arm_kinematics()
    model.q[ARM["left"]] = INITIAL_LEFT
    model.q[ARM["right"]] = INITIAL_RIGHT
    model.q[ARM[side]] = [0.2, 0, 0.3 if side == "right" else -0.3, 0, 0, 0, 0]
    model.d.qpos[:43] = model.q
    mj.mj_fwdPosition(model.m, model.d)
    geometry = ArmIK(model, tuple(ARM)).geometry
    failures = geometry.violations(model.d, limits.workspace.planned_clearance_m, side=side)
    bodies = {model.m.body(model.m.geom_bodyid[g]).name for a, b, *_ in failures for g in (a, b)}
    assert "torso_link" in bodies and f"{side}_elbow_link" in bodies
    with pytest.raises(ValueError, match="clearance|self-contact"):
        geometry.check(model.d, limits.workspace.planned_clearance_m)


def test_passive_axis_is_not_part_of_wrist_ik():
    model = arm_kinematics()
    model.q[ARM["left"]] = INITIAL_LEFT
    model.q[ARM["right"]] = INITIAL_RIGHT
    arm = ArmIK(model, tuple(ARM))
    start = model.q.copy()
    point, rotation = model.pose("left")
    arm.solve("left", point + [0.001, 0., 0.], rotation)
    np.testing.assert_array_equal(model.q[ARM["right"]], start[ARM["right"]])
    assert model.q[20] == start[20]
    assert np.linalg.norm(model.pose("left")[0] - point - [0.001, 0., 0.]) < 0.0001


def test_out_of_range_ik_result_is_never_committed(monkeypatch):
    model = arm_kinematics()
    model.q[ARM["right"]] = INITIAL_RIGHT
    start = model.q.copy()
    arm = ArmIK(model, ("right",))
    bad = INITIAL_RIGHT.copy()
    bad[0] = limits.motor.arm_max_rad[0] + 0.01
    monkeypatch.setattr(model, "solve", lambda *args, **kwargs: (bad, 0.))
    with pytest.raises(ValueError, match="joint limits"):
        arm.solve("right", *model.pose("right"))
    np.testing.assert_array_equal(model.q, start)


def test_blocked_target_does_not_advance_any_joint():
    model = arm_kinematics()
    model.q[ARM["right"]] = INITIAL_RIGHT
    arm = ArmIK(model, ("right",))
    previous = model.q.copy()
    table = model.m.body("mesa").pos[2] + model.m.geom("tampo").size[2]
    with pytest.raises(ValueError, match="table clearance"):
        arm.solve("right", [0.21, -0.25, table + 0.04], np.eye(3))
    np.testing.assert_array_equal(previous, model.q)


@pytest.mark.parametrize("y, pitch, height_mm", [(-0.005, 0.05, 5.), (-0.055, 0., 58.)])
def test_pickup_stays_clear_with_the_same_six_commands(pickup_reply, y, pitch, height_mm):
    # A tilted pelvis with the mug near the midline brings the unconstrained
    # elbow into the torso during seating. Also check the level fixture.
    start = SimpleNamespace(q=np.zeros(43), dq=np.zeros(43), rpy=np.array([0., pitch, 0.]))
    start.q[ARM["right"]] = INITIAL_RIGHT
    start.q[ARM["left"]] = INITIAL_LEFT
    bench = BenchSetup(0.058, 0.083, 0.070, 1.922)
    commands = parse_pickup(pickup_reply["commands"], bench.mug_diameter_m)
    plan = MugPlan(start, (0.265, y), bench, primitives=commands, table_offset_mm=height_mm)
    assert plan.primitives == commands
    assert plan.duration <= limits.motion.duration_s
    model = plan.model
    np.testing.assert_array_equal(model.q[:29], start.q[:29])
    normal = plan.table_basis[:, 2]
    base = plan.table_point + bench.mug_height_m * (np.array([0., 0., 1.]) / normal[2] - normal)
    last = start.q[29:].copy()
    for step, segment in enumerate(plan.segments):
        np.testing.assert_allclose(segment.samples[0], last, atol=1e-8)
        times = segment.times
        if times is None:
            times = np.linspace(0., segment.duration, len(segment.samples))
        speeds = np.abs(np.diff(segment.samples, axis=0)) / np.diff(times)[:, None]
        assert np.all(speeds <= plan._speed_caps() + 1e-8)
        # Check both knots and interpolation against the same measured geometry.
        for t in np.sort(np.r_[times, (times[1:] + times[:-1]) / 2]):
            q = start.q.copy()
            q[29:] = segment.at(t / segment.duration)
            plan.check_geometry(q, limits.workspace.planned_clearance_m)
        last = segment.samples[-1]
        position, rotation = model.pose("right", measured=True)
        if step < 3:
            goal = base + plan.table_basis @ (np.array(commands[step].args[:3]) / 1000)
        if step == 4:
            goal += plan.table_basis @ (np.array(commands[step].args) / 1000)
        assert np.linalg.norm(position - goal) < limits.motion.ik_position_error_m
        assert np.linalg.norm(rotation - plan.table_basis) < limits.motion.ik_rotation_error
        fingers = commands[0].args[6:] if step < 3 else commands[3].args
        np.testing.assert_allclose(last[7:], fingers, atol=1e-10)

    # Measured feedback can drift from a clear target into a positive but
    # insufficient gap, before the two meshes actually touch.
    q = start.q.copy()
    q[12:15] = 0
    q[ARM["right"]] = [0.2, 0., 0.3, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="clearance|self-contact"):
        plan.check_geometry(q, limits.workspace.planned_clearance_m)
