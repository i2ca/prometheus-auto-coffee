"""Narrow the shared command vocabulary to the supervised RGB-D pickup."""

from primitives import Capabilities, Command, parse_batch
from robot_limits import limits as cfg

PICKUP_CAPABILITIES = Capabilities(
    ("pose", "hand", "shift", "hold"), ("right",), ("mug",), max_batch=6
)
WRIST_HEIGHT_MM = 57


def limits(diameter_m):
    """The wrist path in table axes, independent of the measured mug location.

    Keep the same clearance from the observed wall as skills.reach_cup, the
    station's higher wrist and 0.77 of the Dex3 closing pose. These constraints
    apply to *both* adapters. Only the unloaded pace can vary.
    """
    if (
        type(diameter_m) not in (float, int)
        or not cfg.mug.shadow_min_diameter_m <= diameter_m <= cfg.mug.max_diameter_m
    ):
        raise ValueError("Unsupported mug diameter for pickup")
    y = (80 - diameter_m * 1000) / 2 - 58
    return dict(
        diameter_mm=diameter_m * 1000,
        open_above_mm=[-110, round(y - 58, 9), WRIST_HEIGHT_MM + 100],
        lower_beside_mm=[-110, round(y - cfg.motion.pickup_side_offset_mm, 9), WRIST_HEIGHT_MM + 26],
        seat_mm=[-110, round(y, 9), WRIST_HEIGHT_MM],
        orientation_deg=[0, 0, 0],
        open_rad=[0, 0.7, 0, 0, 0, 0, 0],
        close_rad=[0, -0.616, -0.924, 1.001, 0.924, 1.001, 0.924],
        lift_mm=[0, 0, 55],
        pose_seconds_range=list(cfg.motion.pose_seconds),
        close_seconds=0.9,
        lift_seconds=0.9,
        hold_seconds=1.0,
    )


def parse_pickup(raw, diameter_m):
    """Validate all six proposed commands before computing any trajectory."""
    commands = parse_batch(raw, PICKUP_CAPABILITIES)
    check_pickup(commands, diameter_m)
    return commands


def check_pickup(commands, diameter_m):
    """Enforce station restrictions in addition to the shared wire format."""
    if not isinstance(commands, tuple) or not all(isinstance(c, Command) for c in commands):
        raise ValueError("Expected immutable pickup primitives")
    if tuple(c.op for c in commands) != ("pose", "pose", "pose", "hand", "shift", "hold"):
        raise ValueError("Unexpected pickup primitive sequence")
    profile = limits(diameter_m)
    fastest, slowest = profile["pose_seconds_range"]
    for i, field in enumerate(("open_above_mm", "lower_beside_mm", "seat_mm")):
        args = profile[field] + profile["orientation_deg"]
        if i == 0:
            args += profile["open_rad"]
        if commands[i].args != tuple(args) or not fastest <= commands[i].seconds <= slowest:
            raise ValueError(f"Unapproved pickup pose or timing at step {i + 1}")
    for command, name, args in (
        (commands[3], "close", profile["close_rad"]),
        (commands[4], "lift", profile["lift_mm"]),
        (commands[5], "hold", []),
    ):
        if command.args != tuple(args) or command.seconds != profile[name + "_seconds"]:
            raise ValueError(f"Unapproved {name} command or timing")
