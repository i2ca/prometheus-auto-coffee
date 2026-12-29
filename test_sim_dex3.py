"""Offline firmware behavior for the two independent simulated Dex3 hands."""

import numpy as np
import pytest

from sim_dex3 import Dex3Drive


def test_grip_regulation_bounds_error_about_each_measured_finger():
    drive = Dex3Drive()
    assert (drive.kp, drive.kd) == (1.5, 0.2)
    measured = np.linspace(-0.3, 0.3, 7)
    requested = measured + [0, -1, -0.1, 0.2, 0.5, 1, -2]
    original = requested.copy()
    actual = drive.target(requested, measured, 0)
    np.testing.assert_allclose(actual - measured, [0, -0.4, -0.1, 0.2, 0.4, 0.4, -0.4])
    np.testing.assert_array_equal(original, requested)


def test_load_history_is_per_motor_per_hand_with_capped_elapsed_time_and_recovery():
    drive, other = Dex3Drive(), Dex3Drive()
    measured = np.zeros(7)
    # Finger 1 stays below 90% of the cold maximum. Finger 2 is near it
    # but still inside the permitted range. Only fingers 0 and 2 accumulate.
    q = np.array([-1, 0.35, 0.37, 0, 0, 0, 0])
    for _ in range(79):
        previous = drive.target(q, measured, 1.0)
    np.testing.assert_allclose(previous[:3], [-0.4, 0.35, 0.37])
    drive.target(q, measured, 0.04)
    # The current command crosses the four-second boundary. The following
    # command uses the reduced ceiling, including for a direction reversal.
    crossing = drive.target(q, measured, 0.03)
    np.testing.assert_allclose(crossing[:3], [-0.4, 0.35, 0.37])
    torque = drive.kp * drive.target(np.ones(7), measured, 0.01)
    np.testing.assert_allclose(torque, [0.4, 0.6, 0.4, 0.6, 0.6, 0.6, 0.6])
    np.testing.assert_allclose(other.target(np.ones(7), measured, 0.01), 0.4)
    drive.target(measured, measured, 0.02)
    np.testing.assert_allclose(drive.target(np.ones(7), measured, 0.01), 0.4)


def test_hottest_sensor_derates_the_current_ceiling_and_floors_at_thirty_percent():
    drive = Dex3Drive()
    drive.pairs[:, 0] = [49, 50, 57.5, 65, 85, 25, 25]
    drive.pairs[:, 1] = [50, 55, 49, 60, 65, 65, 25]
    requested, measured = np.ones(7), np.zeros(7)
    factors = np.array([1, 1 - 0.7 / 3, 0.65, 0.3, 0.3, 0.3, 1])
    for _ in range(81):
        drive.target(requested, measured, 0.05)
    torque = drive.kp * drive.target(requested, measured, 0.01)
    np.testing.assert_allclose(torque, 0.4 * factors)


def test_heating_continues_after_targets_stop_and_cools_at_rest():
    drive = Dex3Drive()
    assert drive.pairs.shape == (7, 2)
    idle = np.zeros(7)
    torque = np.array([0.5, -0.5, 0.5, 0, 0, 0, 0])
    velocity = np.array([0, 0, -0.3, 0, 0, 0, 0])
    initial = drive.pairs.copy()
    drive.advance(3.0, torque, velocity)
    np.testing.assert_allclose(drive.pairs[0], drive.pairs[1])
    assert drive.pairs[2, 1] > drive.pairs[0, 1] > drive.pairs[0, 0] > initial[0, 0]
    np.testing.assert_allclose(drive.pairs[3:], initial[3:])
    drive.advance(10_000, idle, idle)
    np.testing.assert_allclose(drive.pairs, initial)


def test_invalid_feedback_cannot_produce_a_target():
    drive = Dex3Drive()
    with pytest.raises(ValueError):
        drive.target(np.zeros(7), np.zeros(7), float("nan"))
    with pytest.raises(RuntimeError):
        drive.target(np.zeros(7), np.zeros(6), 0.02)
    drive.pairs[0, 1] = float("nan")
    with pytest.raises(RuntimeError):
        drive.target(np.zeros(7), np.zeros(7), 0.02)
