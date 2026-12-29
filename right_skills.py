"""Prompt examples for moving a 70 mm mug with the right Dex3 hand.

Wrist offsets use table axes in mm and yaw in degrees. Each batch boundary
calls for a fresh observation, including support before either release.
"""

from primitives import Command

_OPEN = (0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0)
_RELEASE = (0.0, 0.7, 0.0, 0.5, 0.5, 0.5, 0.5)
_GRIP = (0.0, -0.616, -0.924, 1.001, 0.924, 1.001, 0.924)


def _pose(frame, x, y, z, seconds, yaw=0):
    return Command("pose", "right", frame, (x, y, z, 0, 0, yaw), seconds)


def _hand(angles):
    return Command("hand", "right", "wrist", angles, 0.9)


def _hold():
    return Command("hold", "both", "table", (), 0.6)


def batches(task_id: str) -> list[list[Command]]:
    match task_id:
        case "place_mug_under_filter":
            # Lower before passing under the cone. At 25 degrees of yaw the
            # held mug is about 71 mm forward and 90 mm left of the wrist.
            # Open the thumb first to reduce drift, then withdraw toward the
            # robot to leave room for the kettle on the right.
            return [
                [
                    Command("shift", "right", "table", (0, 0, -28), 0.8),
                    _pose("grounds", -70.5, -89.5, 86, 1.5, 25),
                    _pose("grounds", -70.5, -89.5, 64.5, 0.7, 25),
                    _hold(),
                ],
                [
                    _hand(_RELEASE),
                    _hand(_OPEN),
                    _pose("table", 120, -210, 145, 1.2),
                    _hold(),
                ],
            ]
        case "pick_up_coffee":
            # Re-enter along the open hand, allowing for the changed wrist
            # offset on an unloaded grasp. Lift just enough to clear the disk.
            return [
                [
                    _pose("table", 120, -210, 145, 1.2),
                    _pose("table", 175, -120, 70, 1.1, 5),
                    _pose("grounds", -72.5, -91.5, 62, 1.0, 25),
                ],
                [
                    _hand(_GRIP),
                    _pose("grounds", -72.5, -91.5, 86, 0.7, 25),
                    _pose("table", 166, -125, 85, 1.1),
                    _pose("table", 140, -180, 125, 1.1, -15),
                    _hold(),
                ],
            ]
        case "serve_coffee":
            # Retract 95 mm along the open hand at -60 degrees, then rise.
            return [
                [
                    _pose("serve", -98, 61, 117, 1.7, -60),
                    _pose("serve", -98, 61, 58, 1, -60),
                    _hold(),
                ],
                [
                    _hand(_OPEN),
                    Command("shift", "right", "table", (-82.272, -47.5, 0), 0.9),
                    Command("shift", "right", "table", (0, 0, 90), 1.2),
                    _hold(),
                ],
            ]
        case _:
            raise ValueError(f"No right-hand example for {task_id!r}")
