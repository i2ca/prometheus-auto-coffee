"""Dex3 grasp, placement, switch and pouring skills for the Ψ0 coffee scene."""

from engine import CLOSE, IDENTITY, MUG_OFFSET, OPEN, TABLE, A, np, rot
from handle import HandleSensor

# Collision-checked waypoints for the +Y handle. Each row gives the wrist
# offset from the kettle in mm, yaw in degrees, then seven Dex3 angles in
# radians (thumb, middle, index). The last row is the fit_grasp.py solution.
# The intermediate poses let the fingertips pass the bar on opposite sides
# before curling into the narrow gap between the handle and the kettle.
# fmt: off
HANDLE_PATH = A([
    [-75.564, 201.025, 145.455, -23.926, -0.02913, -0.01655, 1.09829, -0.76184, -1.15388, -0.74414, -1.19324],
    [-74.699, 191.321, 145.324, -29.175, -0.02248,  0.14377, 1.29563, -0.89479, -1.22221, -0.90216, -1.28194],
    [-79.905, 176.175, 144.904, -26.416, -0.01481,  0.24474, 1.42428, -1.04676, -1.31754, -1.06601, -1.39072],
    [-84.512, 164.289, 144.509, -23.591, -0.00740,  0.33609, 1.55105, -1.18840, -1.42432, -1.21735, -1.51141],
    [-85.161, 155.305, 144.303, -21.517, -0.00349,  0.41663, 1.65522, -1.33547, -1.51803, -1.35913, -1.61845],
    [-87.054, 146.342, 143.926, -18.059,  0.00128,  0.48057, 1.74231, -1.43865, -1.58053, -1.45827, -1.68295],
])
# fmt: on
OFFSET = HANDLE_PATH[-1, :3] * 0.001
HANDLE_ROTATION = rot("z", HANDLE_PATH[-1, 3])
# Extra flexion after seating the palm. Keep the commanded angles within
# the joint ranges, including the nearly fully bent thumb and index tips.
PRELOAD = A([0, 0.09, 0, -0.07, -0.06, -0.07, -0.06])
# Spout tip measured on the 6fa4be_jarra_bico.obj mesh.
LIP = A([-0.059178, 0.0, 0.201533])


def reach_handle(sim, xy):
    """Thread the index and middle fingers through the handle opposite the thumb."""
    base = A([*xy, TABLE + 0.015])
    start = HANDLE_PATH[0]
    p = base + start[:3] * 0.001
    sim.move(
        "left",
        p + [0, 0, 0.065],
        rot("z", start[3]),
        start[4:],
        sec=1.5,
        action="Open the left hand above the handle",
    )
    sim.move("left", p, sec=0.9, action="Straddle the handle")
    for pose in HANDLE_PATH[1:]:
        sim.move(
            "left",
            base + pose[:3] * 0.001,
            rot("z", pose[3]),
            pose[4:],
            sec=0.35,
            action="Curl the fingers through the handle",
        )
    sim.wait(0.30)
    return base + OFFSET


def lift_kettle(sim, height=0.193):
    """Load the wrap against the palm, then raise the wrist without twisting it."""
    p = sim.pose("left")[0]
    sim.move(
        "left",
        hand=HANDLE_PATH[-1, 4:] + PRELOAD,
        sec=0.64,
        action="Secure the handle against the palm",
    )
    sim.wait(0.35)
    grip = HandleSensor(sim.m, sim.d).read()
    if not grip.wrapped or grip.fingers != 3:
        raise RuntimeError(
            f"Stopped before lift. Expected a palm and three-finger wrap. Got {grip}"
        )
    sim.move("left", p + [0, 0, min(0.083, height)], sec=1.0, action="Lift the kettle")
    sim.wait(0.35)
    if height > 0.083:
        sim.move("left", p + [0, 0, height], sec=1.0)
    sim.wait(0.40)
    return p


def pick_kettle(sim, xy, height=0.193):
    reach_handle(sim, xy)
    return lift_kettle(sim, height)


def pour(sim, xy, tilt=65.0, hold=4.0, return_upright=True):
    """Rotate the kettle around its spout to keep the tip over the dripper."""
    center = A([*xy, TABLE + 0.20])
    wrist_to_spout = rot("z", 90) @ LIP - OFFSET

    def arc(t):
        r = rot("x", tilt * t)
        # The initial clearance keeps the kettle body away from the rim.
        # Millimeter offsets compensate for grip deflection under nominal load.
        aim = center + A([0.003, 0.070 * (1 - t) ** 2 - 0.003, 0.198 * (1 - t) + 0.060 * t])
        return aim - r @ wrist_to_spout, r @ HANDLE_ROTATION

    sim.move("left", *arc(0), sec=1.1, action="Move the spout over the dripper")
    sim.move("left", trajectory=arc, sec=3.3, action="Tilt the kettle")
    sim.wait(hold, action="Pour the water")
    if return_upright:
        straighten(sim, arc)
    return arc


def reach_cup(sim, xy, *, table_z=TABLE, wrist_height=0.047, diameter=0.080, basis=IDENTITY):
    """Approach the right wall of an upright mug with an upright hand."""
    # Adjust for the wrist frame and mug mesh in the Ψ0 scene.
    _, x, y = MUG_OFFSET
    p = A([*xy, table_z]) + basis @ [x + 0.010, -y + (0.080 - diameter) / 2, wrist_height]
    sim.move("right", p + basis @ [0, -0.058, 0.10], basis, OPEN, 0.9, "Open the right hand")
    sim.move(
        "right", p + basis @ [0, -0.048, 0.026], basis, sec=0.9, action="Lower the hand beside the mug"
    )
    sim.move("right", p, basis, sec=0.9, action="Position the fingers around the mug")
    return p


def lift_cup(sim, height=0.082, *, basis=IDENTITY):
    """Close the Dex3 and hold the target height through contact forces."""
    p = sim.pose("right")[0]
    sim.move("right", hand=0.77 * CLOSE, sec=0.9, action="Close all three fingers")
    sim.move("right", p + basis[:, 2] * height, basis, sec=0.9, action="Lift the mug")
    sim.wait(0.6, "Hold the mug steady")


def pick_cup(sim, xy, height=0.082, *, table_z=TABLE, wrist_height=0.047, diameter=0.080):
    reach_cup(sim, xy, table_z=table_z, wrist_height=wrist_height, diameter=diameter)
    lift_cup(sim, height)


def place_cup(sim, xy, cup_xy, seat=TABLE + 0.005, clearance=(-0.006, -0.005)):
    """Carry the mug from its camera-measured position to the stand, release and withdraw."""
    wrist = sim.pose("right")[0]
    goal = np.asarray(xy) + clearance
    p = A([*(wrist[:2] + goal - cup_xy), seat + 0.0495])
    sim.move("right", p + [0, -0.13, 0.042], IDENTITY, sec=0.9, action="Carry the mug to the stand")
    sim.move(
        "right", p + [0, -0.13, 0.016], IDENTITY, sec=0.9, action="Lower the mug beside the stand"
    )
    sim.move(
        "right", p + [0, 0, 0.016], IDENTITY, sec=1.5, action="Slide the mug under the dripper"
    )
    sim.move("right", p - [0, 0, 0.001], IDENTITY, sec=0.6, action="Set the mug on the base")
    sim.move("right", hand=OPEN, sec=0.9, action="Release the mug")
    sim.move("right", p + [0, -0.10, 0], IDENTITY, sec=0.9, action="Withdraw the fingers")
    sim.move("right", A([0.214, -0.27, 0.93]), IDENTITY, sec=1.2, action="Retract the right hand")


def press_switch(sim, xy, z=TABLE + 0.027, stroke=0.0055):
    """Press a vertical button with the distal phalanx of the middle finger."""
    p = A([*xy, z]) + [-0.164, -0.004, 0.041]
    sim.move("left", p + [0, 0.053, 0.084], IDENTITY, np.zeros(7), 0.9, "Extend the fingers")
    sim.move("left", p + [0, 0, 0.025], IDENTITY, sec=0.9, action="Align with the button")
    sim.move("left", p - [0, 0, stroke], IDENTITY, sec=1.0, action="Press the button")
    sim.wait(0.15)
    sim.move("left", p + [0, 0, 0.045], IDENTITY, sec=0.65, action="Release the button")
    sim.move(
        "left",
        p + [0.056, 0.10, 0.128],
        IDENTITY,
        sec=1.0,
        action="Move the hand away from the base",
    )


def straighten(sim, arc):
    sim.move("left", trajectory=lambda t: arc(1 - t), sec=3.3, action="Stop the flow")
    sim.wait(0.4, "Hold the kettle upright")
