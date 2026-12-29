"""Pour relative to the filter opening with a passive left wrist pitch.

The six driven arm joints cannot trace the straight-ahead kettle arc. Turn
the upright kettle about vertical first, then tilt it in that heading. The
pose primitive uses world axes, so express the wrist curve as short segments.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from primitives import Command

_HEADING = -15.0
_TILT = 65.0
_WRIST_YAW = -18.059
_WRIST_TO_SPOUT_MM = (87.054, -205.52, 57.607)


def _pose(fraction):
    # The spout moves above the filter as the kettle tilts. Both the wrist
    # orientation and the offset to the spout turn around the same local axis.
    tilt = Rotation.from_euler("ZX", [_HEADING, _TILT * fraction], degrees=True)
    orientation = tilt * Rotation.from_euler("z", _WRIST_YAW, degrees=True)
    tip = np.array([3, -3 + 70 * (1 - fraction) ** 2, 375 - 115 * fraction])
    wrist = tip - tilt.apply(_WRIST_TO_SPOUT_MM)
    rpy = orientation.as_euler("xyz", degrees=True)
    args = tuple(round(float(v), 4) for v in (*wrist, *rpy))
    return Command("pose", "left", "grounds", args, 1.1)


def batches(task_id: str) -> list[list[Command]]:
    """Move the loaded wrist to the pour, tilt and return upright in one batch."""
    if task_id != "pour_water":
        raise ValueError(f"Unsupported pouring task: {task_id}")
    arc = [_pose(t) for t in np.linspace(0, 1, 5)]
    return [[*arc, Command("hold", "both", "table", (), 4.0), *arc[-2::-1]]]
