"""Numerical movement examples for the nine coffee tasks.

Distances are millimetres in table axes. Each landmark supplies only the XY
origin, so even lid-relative heights are measured from the table. Wrist angles
are degrees. Dex3 angles are radians in thumb, middle, index order.
"""

from primitives import Command

_OPEN = (0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0)
_GRIP = (0.0, -0.616, -0.924, 1.001, 0.924, 1.001, 0.924)

# Left wrist XYZ, yaw and finger angles for the +Y handle. The 15 mm base
# height is already included. Reuse the same poses in reverse to let go.
# fmt: off
_HANDLE = (
    (-75.564, 201.025, 160.455, -23.926, (-0.02913, -0.01655, 1.09829, -0.76184, -1.15388, -0.74414, -1.19324)),
    (-74.699, 191.321, 160.324, -29.175, (-0.02248,  0.14377, 1.29563, -0.89479, -1.22221, -0.90216, -1.28194)),
    (-79.905, 176.175, 159.904, -26.416, (-0.01481,  0.24474, 1.42428, -1.04676, -1.31754, -1.06601, -1.39072)),
    (-84.512, 164.289, 159.509, -23.591, (-0.00740,  0.33609, 1.55105, -1.18840, -1.42432, -1.21735, -1.51141)),
    (-85.161, 155.305, 159.303, -21.517, (-0.00349,  0.41663, 1.65522, -1.33547, -1.51803, -1.35913, -1.61845)),
    (-87.054, 146.342, 158.926, -18.059, ( 0.00128,  0.48057, 1.74231, -1.43865, -1.58053, -1.45827, -1.68295)),
)
# fmt: on
_LOADED = (0.00128, 0.57057, 1.74231, -1.50865, -1.64053, -1.52827, -1.74295)


def _pose(side, frame, x, y, z, seconds, yaw=0.0, hand=()):
    return Command("pose", side, frame, (x, y, z, 0.0, 0.0, yaw, *hand), seconds)


def _hold(seconds):
    return Command("hold", "both", "table", (), seconds)


def _handle(index, seconds, *, height=0.0, returning=False, fingers=True):
    x, y, z, yaw, hand = _HANDLE[index]
    if returning:
        # Small lateral correction for the deflection of the loaded grasp.
        x, y = x + 3.5, y - 9.0
    return _pose("left", "lid", x, y, z + height, seconds, yaw, hand if fingers else ())


# Quadratic spout path over the filter. Reverse both the control polygon and
# rotation to straighten the kettle without translating the stream sideways.
_START = (3.0, 67.0, 398.0)
_CONTROL = (3.0, -3.0, 329.0)
_END = (3.0, -3.0, 260.0)
_WRIST_TO_SPOUT = (87.054, -205.52, 57.607)
_UPRIGHT = (0.0, 0.0, -18.059)


def _pivot(start, end, angle_from, angle_to):
    args = (*start, *_CONTROL, *end, *_WRIST_TO_SPOUT, *_UPRIGHT, 0, angle_from, angle_to)
    return Command("pivot", "left", "grounds", args, 3.3)


def examples(task_id: str) -> list[list[Command]]:
    """Return fresh batches. The boundaries allow reobservation before continuing."""
    match task_id:
        case "pick_up_mug":
            return [
                [
                    _pose("right", "mug", -110, -116, 147, 0.9, hand=_OPEN),
                    _pose("right", "mug", -110, -106, 73, 0.9),
                    _pose("right", "mug", -110, -58, 47, 0.9),
                ],
                [
                    Command("hand", "right", "wrist", _GRIP, 0.9),
                    Command("shift", "right", "table", (0, 0, 82), 0.9),
                    _hold(0.6),
                    _hold(0.56),
                ],
            ]
        case "place_mug_under_filter":
            # The lifted rim was 102 mm forward and 57 mm left of the wrist.
            # Leave 6 mm and 5 mm clearance from the stand's nominal center.
            return [
                [
                    _pose("right", "grounds", -108, -192, 96.5, 0.9),
                    _pose("right", "grounds", -108, -192, 70.5, 0.9),
                    _pose("right", "grounds", -108, -62, 70.5, 1.5),
                    _pose("right", "grounds", -108, -62, 53.5, 0.6),
                    Command("hand", "right", "wrist", _OPEN, 0.9),
                    _pose("right", "grounds", -108, -162, 54.5, 0.9),
                    _pose("right", "table", 214, -270, 145, 1.2),
                    _hold(0.56),
                ]
            ]
        case "turn_on_kettle":
            return [
                [
                    _pose("left", "switch", -164, 49, 152, 0.9, hand=(0.0,) * 7),
                    _pose("left", "switch", -164, -4, 93, 0.9),
                    _pose("left", "switch", -164, -4, 62.5, 1.0),
                    _hold(0.15),
                    _pose("left", "switch", -164, -4, 113, 0.65),
                    _pose("left", "switch", -108, 96, 196, 1.0),
                ]
            ]
        case "wait_for_boil":
            return [[Command("wait_until", "both", "boiled", (), 5.0), _hold(0.56)]]
        case "pick_up_kettle":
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
                    Command("shift", "left", "table", (0, 0, 110), 1.0),
                    _hold(0.40),
                    _hold(0.56),
                ],
            ]
        case "pour_water":
            return [
                [
                    _pose("left", "grounds", -84.054, 272.52, 340.393, 1.1, yaw=-18.059),
                    _pivot(_START, _END, 0, 65),
                    _hold(4.0),
                    _pivot(_END, _START, 65, 0),
                    _hold(0.4),
                    _hold(0.56),
                ]
            ]
        case "return_kettle":
            # Use the original lid landmark, measured before pickup.
            return [
                [
                    _handle(-1, 1.1, height=193, returning=True, fingers=False),
                    _handle(-1, 1.5, height=22, returning=True, fingers=False),
                    _handle(-1, 0.65, height=4, returning=True, fingers=False),
                    _hold(0.2),
                ],
                [
                    Command("hand", "left", "wrist", _HANDLE[-1][4], 0.65),
                    *(_handle(i, 0.35, height=3, returning=True) for i in range(4, -1, -1)),
                    _handle(0, 1.0, height=85, returning=True, fingers=False),
                    _hold(0.5),
                    Command("wait_until", "both", "drained", (), 10.0),
                ],
            ]
        case "pick_up_coffee":
            # Slide out with just 17 mm clearance before lifting past the filter.
            return [
                [
                    _pose("right", "grounds", -108, -161, 52, 1.2, hand=_OPEN),
                    _pose("right", "grounds", -108, -61, 52, 0.9),
                ],
                [
                    Command("hand", "right", "wrist", _GRIP, 0.9),
                    _pose("right", "grounds", -108, -61, 69, 0.65),
                    _pose("right", "grounds", -108, -191, 69, 1.5),
                    _pose("right", "grounds", -108, -191, 127, 0.9),
                    _hold(0.7),
                ],
            ]
        case "serve_coffee":
            # At -60° yaw the 95 mm withdrawal points back and to the right.
            # Relative shifts preserve the height of any final settling step.
            return [
                [
                    _pose("right", "serve", -105.729473, 67.128820, 117, 1.7, yaw=-60),
                    _pose("right", "serve", -105.729473, 67.128820, 48, 1.0, yaw=-60),
                ],
                [
                    Command("hand", "right", "wrist", _OPEN, 0.9),
                    Command("shift", "right", "table", (-82.272413, -47.5, 0), 0.9),
                    Command("shift", "right", "table", (0, 0, 160), 1.2),
                    _pose("right", "table", 132, -160, 275, 1.6, yaw=-20),
                    _hold(0.7),
                ],
            ]
        case _:
            raise ValueError(f"No coffee demonstration for {task_id!r}")
