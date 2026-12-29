"""Left Dex3 kettle grasp and release relative to the original lid landmark."""

from coffee_examples import _HANDLE, _handle, _hold, _pose
from primitives import Command

# Extra flexion after threading the fingers. The pressure on the grip
# transfers between the palm and the curled fingers as the wrist rotates.
_LOADED = (0.00128, 0.62057, 1.74231, -1.55865, -1.73053, -1.56827, -1.74295)


def batches(task_id: str) -> list[list[Command]]:
    """Keep the grip during transport. Check support before the release batch."""
    if task_id == "pick_up_kettle":
        return [
            [
                _handle(0, 1.5, height=65),
                _handle(0, 0.9, fingers=False),
                *(_handle(i, 0.35) for i in range(1, len(_HANDLE))),
                _hold(0.30),
                Command("hand", "left", "wrist", _LOADED, 0.64),
                _hold(0.35),
            ],
            [
                Command("shift", "left", "table", (0, 0, 83), 1.0),
                _hold(0.35),
                Command("shift", "left", "table", (0, 0, 17), 1.0),
                _hold(0.96),
            ],
        ]
    if task_id == "return_kettle":
        # The loaded wrist deflects towards the robot's left and down.
        # Retrace the unloaded grasp, then clear the top crosspiece with
        # another 20 mm of lateral withdrawal before raising the thumb.
        x, y, z, yaw, hand = _HANDLE[0]
        return [
            [
                _pose("left", "lid", -84, 129, 260, 1.1, yaw=-18),
                _pose("left", "lid", -84, 129, 186, 1.5, yaw=-18),
                _pose("left", "lid", -84, 129, 174, 0.65, yaw=-18),
                _hold(0.2),
            ],
            [
                Command("hand", "left", "wrist", _HANDLE[-1][4], 0.65),
                *(_handle(i, 0.35) for i in range(len(_HANDLE) - 2, 0, -1)),
                _pose("left", "lid", x, y + 20, z, 0.35, yaw, hand),
                _pose("left", "lid", x, y + 20, z + 82, 1.0, yaw),
                _hold(0.50),
                Command("wait_until", "both", "drained", (), 10.0),
            ],
        ]
    raise ValueError(f"Unsupported kettle task: {task_id}")
