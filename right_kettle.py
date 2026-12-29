"""Astra examples for a right Dex3 and a kettle facing 30° back from −Y.

Offsets are in millimeters from the observed base or filter axis. The
approach threads the index and middle fingers through the handle before
loading the palm. Each batch boundary returns control to the planner.
"""

from math import cos, radians, sin

import numpy as np
from scipy.spatial.transform import Rotation

from coffee_examples import _OPEN, _hold, _pose
from primitives import Command

# Wrist XYZ (mm), yaw (degrees), then thumb/middle/index (rad) for the −Y handle.
# Keep thumb 0 at its neutral target. The opening between the rails is just
# wide enough to rotate the fingers in while moving the palm closer.
# fmt: off
_HANDLE = (
    (-75.564, -201.025, 160.455, 23.926, (0,  0.01655, -1.09829, 0.76184, 1.15388, 0.74414, 1.19324)),
    (-74.699, -191.321, 160.324, 29.175, (0, -0.14377, -1.29563, 0.89479, 1.22221, 0.90216, 1.28194)),
    (-79.905, -176.175, 159.904, 26.416, (0, -0.24474, -1.42428, 1.04676, 1.31754, 1.06601, 1.39072)),
    (-84.512, -164.289, 159.509, 23.591, (0, -0.33609, -1.55105, 1.18840, 1.42432, 1.21735, 1.51141)),
    (-85.161, -155.305, 159.303, 21.517, (0, -0.41663, -1.65522, 1.33547, 1.51803, 1.35913, 1.61845)),
    (-87.054, -146.342, 158.926, 18.059, (0, -0.48057, -1.74000, 1.43865, 1.58053, 1.45827, 1.68295)),
)
# fmt: on
_LOADED = (0, -0.62057, -1.74, 1.55865, 1.73053, 1.56827, 1.74)
_BASE_TURN = -30.0


def _base_pose(x, y, z, yaw, seconds, hand=(), *, pitch=0):
    angle = radians(_BASE_TURN)
    dx = cos(angle) * x - sin(angle) * y
    dy = sin(angle) * x + cos(angle) * y
    args = (round(dx, 4), round(dy, 4), z, 0, pitch, round(yaw + _BASE_TURN, 4), *hand)
    return Command("pose", "right", "kettle_base", args, seconds)


def _handle(i, seconds, *, height=0, withdraw=0, fingers=True):
    x, y, z, yaw, hand = _HANDLE[i]
    return _base_pose(x, y - withdraw, z + height, yaw, seconds, hand if fingers else ())


def _pour(fraction, *, pitch_correction=0):
    # Turn the upright kettle to the pouring heading, then rotate both the
    # wrist and the wrist-to-spout displacement around the kettle's local X.
    tilt = Rotation.from_euler("ZX", [15.0, -65.0 * fraction], degrees=True)
    orientation = tilt * Rotation.from_euler("z", _HANDLE[-1][3], degrees=True)
    tip = np.array([3, 3 - 70 * (1 - fraction) ** 2, 375 - 115 * fraction])
    wrist = tip - tilt.apply([87.054, 205.52, 57.607])
    rpy = orientation.as_euler("xyz", degrees=True)
    rpy[1] += pitch_correction
    args = tuple(round(float(v), 4) for v in (*wrist, *rpy))
    return Command("pose", "right", "grounds", args, 1.1)


def batches(task_id: str) -> list[list[Command]]:
    if task_id == "pick_up_kettle":
        # From the mug withdrawal pose, curling on a direct diagonal sweeps
        # the upper rail. Reach the outside of the handle with straight fingers
        # first. The waypoint is relative to the observed base and also works
        # when the hand is already clear after operating the switch.
        return [
            [
                _pose("right", "kettle_base", -223, -180, 196, 1.0, hand=(0.0,) * 7),
                # Keep the curled thumb outside the raised power button.
                # Close the lateral gap only while descending to the opening.
                _handle(0, 1.5, height=65, withdraw=25),
                _hold(0.30),
            ],
            [
                _handle(0, 0.9, fingers=False),
                *(_handle(i, 0.35) for i in range(1, len(_HANDLE))),
                _hold(0.30),
                Command("hand", "right", "wrist", _LOADED, 0.64),
                _hold(0.35),
            ],
            [
                Command("shift", "right", "table", (0, 0, 83), 1.0),
                _hold(0.35),
                # Compensate wrist deflection under the load to keep the jar upright.
                _base_pose(-87.054, -146.342, 258.926, 19.059, 1.0, pitch=-6),
                _hold(0.96),
            ],
        ]
    if task_id == "pour_water":
        arc = [_pour(t) for t in np.linspace(0, 1, 5)]
        # Reverse the arc and level the loaded handle at its new heading.
        return [[*arc, _hold(4.6), *arc[-2:0:-1], _pour(0, pitch_correction=-4)]]
    if task_id == "return_kettle":
        return [
            [
                # Approach the original base with the offset of the loaded grip.
                _base_pose(-84, -123, 260, 18, 1.1),
                _base_pose(-84, -123, 182, 18, 1.5),
                _base_pose(-84, -123, 170, 18, 0.65),
                _hold(0.2),
            ],
            [
                Command("hand", "right", "wrist", _HANDLE[-1][4], 0.65),
                *(_handle(i, 0.35) for i in range(len(_HANDLE) - 2, 0, -1)),
                _handle(0, 0.35, withdraw=20),
                _handle(0, 1.0, height=82, withdraw=20, fingers=False),
                Command("hand", "right", "wrist", _OPEN, 0.9),
                _hold(0.50),
                Command("wait_until", "both", "drained", (), 10.0),
            ],
        ]
    raise ValueError(f"Unsupported kettle task: {task_id}")
