"""Synthetic checks of the Dex3 slew and tracking intervals."""

import numpy as np
import pytest

from robot_limits import session_limits
from robot_signals import bounded_targets


def test_all_conflicting_fingers_use_controller_order_and_bounded_command():
    arm = np.zeros(7)
    previous = np.array([0., -0.48, 0., 0.57, 0., 0.10, 0.])
    measured = np.array([0., -0.18, 0., 0.25, 0., 0.40, 0.])
    requested = np.array([0., -0.6, 0., 0.70, 0., 0.41, 0.8])
    with pytest.raises(RuntimeError, match="Dex3 moved outside the target envelope") as caught:
        bounded_targets(arm, requested, arm, previous, measured, 0.02)
    message = str(caught.value)
    assert message.count("right_hand_") == 3
    assert "right_hand_thumb_1_joint (hand[1], model q[37])" in message
    assert "last bounded -0.480000 rad | requested -0.600000 rad | measured -0.180000 rad" in message
    assert "right_hand_middle_0_joint (hand[3], model q[39])" in message
    assert "tracking error 0.32 rad | deficit 0.05 rad" in message
    assert "right_hand_index_0_joint (hand[5], model q[41])" in message
    assert message.count("tracking error 0.3 rad | deficit 0.03 rad") == 2
    # A requested target far from the measured hand can still be clipped safely.
    assert "index_1_joint" not in message


def test_capped_interval_and_custom_limits_in_diagnostic():
    zero = np.zeros(7)
    measured = zero.copy()
    measured[6] = 0.24
    with session_limits({"motor": {
        "hand_tracking_rad": 0.2, "hand_speed_rad_s": 0.5, "max_step_s": 0.03,
    }}), pytest.raises(RuntimeError) as caught:
        bounded_targets(zero, zero, zero, zero, measured, 0.08, handle=True)
    message = str(caught.value)
    assert "limits.motor.hand_tracking_rad = 0.2 rad" in message
    assert "limits.motor.hand_speed_rad_s = 0.5 rad/s" in message
    assert "dt 0.08 s | limits.motor.max_step_s = 0.03 s | credited 0.03 s" in message
    assert "available slew 0.015 rad" in message
    assert "right_hand_index_1_joint (hand[6], model q[42])" in message
    assert "tracking error 0.24 rad | deficit 0.025 rad" in message


def test_touching_intervals_are_allowed_but_no_extra_tolerance_is_applied():
    zero = np.zeros(7)
    measured = zero.copy()
    # Exactly representable binary fractions make the boundary unambiguous.
    dt = 0.03125
    measured[4] = 0.25 + dt
    arm, hand = bounded_targets(zero, zero, zero, zero, measured, dt)
    np.testing.assert_array_equal(arm, zero)
    np.testing.assert_array_equal(hand, [0., 0., 0., 0., dt, 0., 0.])
    measured[4] = np.nextafter(measured[4], np.inf)
    with pytest.raises(RuntimeError, match="right_hand_middle_1_joint"):
        bounded_targets(zero, zero, zero, zero, measured, dt)
