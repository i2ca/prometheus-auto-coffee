"""Detached motion preflight tests with synthetic joint and landmark measurements."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import left_pour
import left_skills
from coffee_examples import examples
from engine import ARM, HAND, OPEN
from motion_control import resolve_target
from primitives import Capabilities, parse_batch
from real_motion import INITIAL_LEFT, INITIAL_RIGHT, PERIOD, REST_LEFT
from robot_limits import limits, session_limits
from sequence_ik import SequenceIK


@pytest.fixture
def start():
    q = np.zeros(43)
    q[ARM["left"]] = INITIAL_LEFT
    q[20] = REST_LEFT[5]
    q[HAND["left"]] = -OPEN
    q[ARM["right"]] = INITIAL_RIGHT
    q[HAND["right"]] = OPEN
    return SimpleNamespace(q=q, rpy=np.zeros(3))


def check_rates(before, path, side):
    steps = np.abs(np.diff(np.vstack([before, path]), axis=0))
    for group, speed in ((ARM, "arm_speed_rad_s"), (HAND, "hand_speed_rad_s")):
        cap = min(getattr(limits.motion, speed), getattr(limits.motor, speed))
        assert np.max(steps[:, group[side]]) <= cap * PERIOD + 1e-12
        other = "left" if side == "right" else "right"
        assert not steps[:, group[other]].any()
    assert not steps[:, 20].any()


def test_right_wrist_then_fingers_preserve_the_other_arm_and_passive_pitch(start):
    plan = SequenceIK(start, 0.058)
    goal = np.array([0.21, -0.2, 0.10])
    path = plan.compile("right", goal, np.eye(3))
    check_rates(start.q, path, "right")
    np.testing.assert_array_equal(plan.q, path[-1])
    pos, rot = plan.wrist("right")
    assert np.linalg.norm(pos - goal) < limits.motion.ik_position_error_m
    assert np.linalg.norm(rot - np.eye(3)) < limits.motion.ik_rotation_error
    close = plan.compile("right", hand=[0, -0.5, -0.85, 1, 0.8, 1, 0.8])
    check_rates(path[-1], close, "right")
    np.testing.assert_array_equal(plan.wrist("right")[0], pos)
    plan.check(close[-1])
    torque = plan.gravity(start, close[-1])
    assert torque.shape == (14,) and np.isfinite(torque).all()
    assert torque[5] == 0


@pytest.mark.parametrize("offset", [0.032, -0.012])
def test_tilted_table_aligns_wrist_feedback_ik_and_collision_geometry(start, offset):
    basis = Rotation.from_euler("xy", [0.04, -0.03]).as_matrix()
    up = basis[:, 2]
    plan = SequenceIK(start, offset, table_basis=basis)
    m, d = plan.model.m, plan.model.d
    pelvis = m.body("pelvis").pos
    pos, rot = plan.wrist("right")
    p, r = plan.model.pose("right")
    np.testing.assert_allclose(pos, basis.T @ (p - pelvis) - [0, 0, offset])
    np.testing.assert_allclose(rot, basis.T @ r)

    goal = np.array([0.21, -0.20, 0.10])
    path = plan.compile("right", goal, np.eye(3))
    check_rates(start.q, path, "right")
    p, r = plan.model.pose("right")
    target = pelvis + basis @ goal + offset * up
    assert np.linalg.norm(p - target) < limits.motion.ik_position_error_m
    assert np.linalg.norm(r - basis) < limits.motion.ik_rotation_error
    plan.check(path[-1])
    normal = d.geom_xmat[plan.table].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(normal, up)
    top = d.geom_xpos[plan.table] + normal * m.geom_size[plan.table, 2]
    assert (top - pelvis) @ up == pytest.approx(offset)
    with pytest.raises(ValueError, match="table clearance"):
        plan.compile("right", [0.21, -0.20, 0.0], np.eye(3))
    np.testing.assert_array_equal(plan.q, path[-1])


@pytest.mark.parametrize(
    "basis",
    [np.diag([-1, 1, 1]), np.diag([1, 1, 1.01]), Rotation.from_euler("x", 0.5).as_matrix()],
)
def test_rejects_invalid_table_basis(start, basis):
    with pytest.raises(ValueError, match="tabletop orientation"):
        SequenceIK(start, 0.032, table_basis=basis)


def test_bilateral_rejections_do_not_advance_targets(start):
    plan = SequenceIK(start, 0.058)
    with pytest.raises(ValueError, match="table clearance"):
        plan.compile("right", [0.21, -0.20, 0.0], np.eye(3))
    with pytest.raises(ValueError, match="Unreachable"):
        plan.compile("left", [1, 0.2, 0.1], np.eye(3))
    for side, angles in (("right", [0, 0, 1, 0, 0, 0, 0]), ("left", [0, 0, -1, 0, 0, 0, 0])):
        with pytest.raises(ValueError, match="hand target"):
            plan.compile(side, hand=angles)
    with pytest.raises(RuntimeError, match="finite"):
        plan.compile("left", [np.nan, 0, 0])
    np.testing.assert_array_equal(plan.q, start.q)
    plan.q[20] += 0.01
    with pytest.raises(ValueError, match="passive"):
        plan.compile("right", hand=OPEN)


def test_shorter_motor_time_credit_retimes_every_finger_sample(start):
    with session_limits({"motor": {"max_step_s": PERIOD / 4}}):
        plan = SequenceIK(start, 0.058)
        path = plan.compile("left", hand=np.zeros(7))
        hand = np.vstack([start.q, path])[:, HAND["left"]]
        cap = limits.motor.max_step_s * limits.motor.hand_speed_rad_s
        assert np.max(np.abs(np.diff(hand, axis=0))) <= cap + 1e-12
        np.testing.assert_allclose(hand[-1], 0)


def test_loaded_left_wrist_can_tilt_and_straighten_without_releasing(start):
    plan = SequenceIK(start, 0.058)
    anchors = {
        "grounds": np.array([0.34, -0.014, 0]),
        "lid": np.array([0.335, 0.15, 0]),
        "switch": np.array([0.252, 0.234, 0]),
    }
    port = SimpleNamespace(wrist=plan.wrist, origin=anchors.__getitem__)
    caps = Capabilities(
        ("pose", "shift", "hand", "hold", "wait_until"), ("left",), tuple(anchors), ("drained",)
    )

    def compile_batch(batch):
        orientations = []
        for cmd in parse_batch([c.as_dict() for c in batch], caps):
            if cmd.op in ("hold", "wait_until"):
                continue
            before = plan.q.copy()
            target = resolve_target(port, cmd)
            path = plan.compile(cmd.side, seconds=cmd.seconds, **vars(target))
            check_rates(before, path, cmd.side)
            assert np.all(path[:, 15:] >= plan.lo[15:])
            assert np.all(path[:, 15:] <= plan.hi[15:])
            orientations.append(plan.wrist(cmd.side)[1])
        return orientations

    for batch in examples("turn_on_kettle"):
        compile_batch(batch)
    for batch in left_skills.batches("pick_up_kettle"):
        compile_batch(batch)
    fingers = plan.q[HAND["left"]].copy()
    (pour,) = left_pour.batches("pour_water")
    rotations = compile_batch(pour)
    tilt = np.degrees(np.arccos(np.clip([r[2, 2] for r in rotations], -1, 1)))
    assert 64 < max(tilt) < 66
    assert tilt[0] < 0.1 and tilt[-1] < 0.1
    np.testing.assert_array_equal(plan.q[HAND["left"]], fingers)
    for batch in left_skills.batches("return_kettle"):
        compile_batch(batch)
