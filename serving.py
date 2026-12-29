"""MuJoCo return and service motions for an upright kettle and a full mug.

All Cartesian targets use measured landmarks and the coffee scene frame, in
meters. Contacts guard each release. Neither object is attached to a hand.
"""

import numpy as np

from engine import CLOSE, IDENTITY, OPEN, TABLE, rot
from skills import HANDLE_PATH, HANDLE_ROTATION, OFFSET

# At the robot's right, 165 mm inside the table edge and clear of the appliances.
SERVE_XY = (0.315, -0.335)


def _touching(sim, name):
    """Bodies in contact with the object, independent of contact ordering."""
    obj = sim.m.body(name).id
    other = set()
    for a, b in sim.m.geom_bodyid[sim.d.contact.geom]:
        if a == obj or b == obj:
            other.add(sim.m.body(b if a == obj else a).name)
    return other


def _check_grip(sim):
    contacts = _touching(sim, "copo")
    if not (
        any(name.startswith("right_hand_thumb_") for name in contacts)
        and any(name.startswith(("right_hand_middle_", "right_hand_index_")) for name in contacts)
    ):
        raise RuntimeError("Coffee mug needs opposing finger contact")


def return_kettle(sim, kettle_xy):
    """Set the straightened kettle on its original base, then back out of the handle."""
    # Account for compliant handle deflection after pouring. Reverse the finger
    # waypoints about the same corrected origin as the loaded wrist.
    base = np.array([*kettle_xy, TABLE + 0.015]) + [0.0035, -0.009, 0]
    p = base + OFFSET
    sim.move("left", p + [0, 0, 0.193], HANDLE_ROTATION, sec=1.1, action="Return over the base")
    sim.move("left", p + [0, 0, 0.022], sec=1.5, action="Lower the upright kettle")
    sim.move("left", p + [0, 0, 0.004], sec=0.65, action="Seat the kettle on its base")
    sim.wait(0.20)
    if "base_eletrica" not in _touching(sim, "chaleira"):
        raise RuntimeError("Kettle is unsupported. Keep the handle grasp.")
    sim.move("left", hand=HANDLE_PATH[-1, 4:], sec=0.65, action="Relax the grip")
    for pose in HANDLE_PATH[-2::-1]:
        sim.move(
            "left",
            base + pose[:3] * 0.001 + [0, 0, 0.003],
            rot("z", pose[3]),
            pose[4:],
            sec=0.35,
            action="Uncurl the fingers through the handle",
        )
    above = base + HANDLE_PATH[0, :3] * 0.001 + [0, 0, 0.085]
    sim.move("left", above, sec=1.0, action="Clear the kettle handle")
    sim.wait(0.5)


def lift_coffee(sim, filter_xy):
    """Grasp beneath the dripper and slide clear before raising the full mug."""
    # The dripper blocks a vertical approach. Follow the open side of its
    # stand and allow only 17 mm of upward travel until the mug clears it.
    p = np.array([*filter_xy, TABLE]) + [-0.108, -0.061, 0.052]
    sim.move("right", p + [0, -0.10, 0], IDENTITY, OPEN, sec=1.2, action="Approach the coffee mug")
    sim.move("right", p, sec=0.9, action="Reach beneath the dripper")
    sim.move("right", hand=0.77 * CLOSE, sec=0.9, action="Grasp the coffee mug")
    _check_grip(sim)
    sim.move("right", p + [0, 0, 0.017], sec=0.65, action="Lift clear of the stand")
    sim.move("right", p + [0, -0.13, 0.017], sec=1.5, action="Slide out from under the dripper")
    _check_grip(sim)
    sim.move("right", p + [0, -0.13, 0.075], sec=0.9, action="Raise the coffee mug")
    sim.wait(0.7, "Hold the coffee steady")
    _check_grip(sim)


def serve_coffee(sim, xy=SERVE_XY):
    """Turn toward the serving point, set the mug down and clear the hand."""
    _check_grip(sim)
    # Yaw leaves the drink level. The offset includes the small displacement
    # of the mug as the fingers open against the table-supported grip.
    r = rot("z", -60)
    p = np.array([*xy, TABLE]) - r @ [0.111, 0.058, -0.048]
    sim.move("right", p + [0, 0, 0.069], r, sec=1.7, action="Carry the coffee to the serving point")
    sim.move("right", p, sec=1.0, action="Set the mug on the table")
    # Millimeter-scale variation in the rim fit changes the registered grip
    # height. Allow one slow 1 mm settling step with the fingers still closed.
    if "mesa" not in _touching(sim, "copo"):
        _check_grip(sim)
        p[2] -= 0.001
        sim.move("right", p, sec=0.3, action="Settle the mug onto the table")
    if "mesa" not in _touching(sim, "copo"):
        raise RuntimeError("Mug has no table support. Keep the grip.")
    sim.move("right", hand=OPEN, sec=0.9, action="Release the coffee mug")
    # Pull straight out and raise the fingertips above the rim before turning.
    sim.move("right", p + r @ [0, -0.095, 0], sec=0.9, action="Withdraw the open hand")
    sim.move("right", p + r @ [0, -0.095, 0.16], sec=1.2, action="Lift the fingers clear")
    sim.move(
        "right",
        np.array([0.132, -0.16, 1.06]),
        rot("z", -20),
        sec=1.6,
        action="Clear the serving area",
    )
    sim.wait(0.7, "Coffee ready for pickup")
