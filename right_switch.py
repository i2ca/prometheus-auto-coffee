"""Right Dex3 prompt example for a button on top of the kettle handle."""

from coffee_examples import _hold, _pose
from kettle_switch import BUTTON_TOP_M
from primitives import Command


def batches(task_id: str) -> list[list[Command]]:
    """Press with the extended middle finger, release and clear the handle."""
    if task_id != "turn_on_kettle":
        raise ValueError(f"Unsupported switch task: {task_id}")
    # The switch origin is the measured center projected onto the table.
    # With the wrist level, the extended middle fingertip is 194 mm forward,
    # 2 mm to the right and about 37 mm below the wrist. Press about 4 mm.
    top = round(1000 * BUTTON_TOP_M, 2)
    return [
        [
            _pose("right", "switch", -255, -94, top + 58, 1.0, hand=(0.0,) * 7),
            _pose("right", "switch", -194, 2, top + 65, 0.9),
            _pose("right", "switch", -194, 2, top + 33, 1.0),
            _hold(0.18),
            _pose("right", "switch", -194, 2, top + 65, 0.75),
            _pose("right", "switch", -255, -94, top + 58, 1.0),
        ]
    ]
