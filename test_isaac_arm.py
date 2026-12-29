"""Check the standalone PhysX contract without importing Kit or moving a robot."""

from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree

import numpy as np
import pytest

from engine import SCENE
from isaac_arm import JOINTS, Arm


def test_isaac_joint_names_follow_the_shared_engine_order():
    world = ElementTree.parse(SCENE).find("./worldbody/body[@name='pelvis']")
    assert tuple(j.get("name") for j in world.iter("joint")) == JOINTS
    assert JOINTS[20] == "left_wrist_pitch_joint"


def test_isaac_arm_refuses_incomplete_or_unanchored_articulation():
    arm = Arm.__new__(Arm)
    metadata = SimpleNamespace(fixed_base=False, dof_names=JOINTS)
    view = SimpleNamespace(count=1, shared_metatype=metadata)
    with pytest.raises(RuntimeError, match="fixed-base"):
        arm._bind(view)
    metadata.fixed_base = True
    metadata.dof_names = [*JOINTS[:-1], JOINTS[0]]
    with pytest.raises(RuntimeError, match="43-joint"):
        arm._bind(view)


def test_isaac_commands_and_samples_permute_independently_and_preserve_sdk20():
    # PhysX assigns DOF order by the parsed link tree, not by the SDK.
    native = np.random.default_rng(31).permutation(len(JOINTS))
    view = Mock(count=1)
    view.shared_metatype = SimpleNamespace(fixed_base=True, dof_names=[JOINTS[i] for i in native])
    support = np.linspace(-1, 1, 43)
    view.get_gravity_compensation_forces.return_value = support[None, native]
    arm = Arm.__new__(Arm)
    arm.rest = np.arange(43) / 100.0
    arm._bind(view)
    np.testing.assert_allclose(view.set_dof_positions.call_args.args[0], arm.rest[None, native])
    targets = arm.rest + 0.1
    gravity = np.linspace(-2.0, 2.0, 14)
    arm.apply(targets, gravity)
    expected = targets.copy()
    expected[20] = arm.rest[20]
    effort = np.zeros(43)
    effort[0:15] = support[0:15]
    effort[12] = 0.0
    effort[15:22], effort[29:36] = gravity[:7], gravity[7:]
    effort[20] = 0.0
    np.testing.assert_allclose(
        view.set_dof_position_targets.call_args.args[0], expected[None, native]
    )
    np.testing.assert_allclose(
        view.set_dof_actuation_forces.call_args.args[0], effort[None, native]
    )
    assert view.set_dof_positions.call_count == 1
    view.get_dof_positions.return_value = arm.rest[None, native]
    view.get_dof_velocities.return_value = -support[None, native]
    view.get_dof_projected_joint_forces.return_value = support[None, native]
    q, dq, tau = arm.state()
    np.testing.assert_array_equal(q, arm.rest)
    np.testing.assert_array_equal(dq, -support)
    support[20] = 0.0
    np.testing.assert_array_equal(tau, support)

    with pytest.raises(RuntimeError, match="finite"):
        arm.apply(targets, np.full(14, np.nan))
    assert view.set_dof_position_targets.call_count == 2
