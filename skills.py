"""Dex3 grasp, placement, switch and pouring skills for the Ψ0 coffee scene."""

from engine import CLOSE, IDENTITY, MUG_OFFSET, OPEN, TABLE, A, np, rot

# G1 MJCF joint order follows the thumb, middle finger and index finger.
# The grasp fit minimizes fingertip gaps and deviations from opposing surface
# normals while keeping the fingers clear of the kettle body and crossbars.
SHAPE = A([-0.17993, 0.21948, 0.83612, -0.80877, -1.13649, -0.86399, -0.97610])
# Loaded PD target. The offset from the initial hand shape comes from
# J^T f / kp with opposing forces of 19 N and 2 x 9.5 N, using kp = 12.
PINCH = A([-0.171958, 0.339657, 0.884910, -0.873068, -1.169357, -0.927894, -1.007625])
# Wrist offset from the kettle origin with the handle facing +Y.
OFFSET = A([-0.125056, 0.170049, 0.139793])
# Spout tip measured on the 6fa4be_jarra_bico.obj mesh.
LIP = A([-0.059178, 0.0, 0.201533])


def reach_handle(sim, xy):
    """Position the fingertips on opposite sides of the handle."""
    p = A([*xy, TABLE + 0.015]) + OFFSET
    sim.move(
        "left",
        p + [0, 0.071, 0.072],
        IDENTITY,
        0.70 * SHAPE,
        sec=1.5,
        action="Prepare the left hand",
    )
    sim.move("left", p + [0, 0.050, 0], IDENTITY, sec=0.9, action="Approach the handle")
    sim.move("left", p, IDENTITY, sec=0.7, action="Align the fingertips")
    return p


def lift_kettle(sim, height=0.193):
    """Grip the handle with the fingertips and raise the load in two stages."""
    p = sim.pose("left")[0]
    sim.move("left", hand=PINCH, sec=0.64, action="Grip the handle")
    sim.wait(0.30)
    sim.move("left", p + [0, 0, min(0.083, height)], IDENTITY, sec=1.0, action="Lift the kettle")
    sim.wait(0.35)
    if height > 0.083:
        sim.move("left", p + [0, 0, height], IDENTITY, sec=1.0)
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
        aim = center + A([-0.008, 0.070 * (1 - t) ** 2 - 0.002, 0.198 * (1 - t) + 0.060 * t])
        return aim - r @ wrist_to_spout, r

    sim.move("left", *arc(0), sec=1.1, action="Move the spout over the dripper")
    sim.move("left", trajectory=arc, sec=3.3, action="Tilt the kettle")
    sim.wait(hold, action="Pour the water")
    if return_upright:
        straighten(sim, arc)
    return arc


def reach_cup(sim, xy):
    """Approach an 80 mm cylinder from its right side with an upright hand."""
    # Adjust for the wrist frame and mug mesh in the Ψ0 scene.
    _, x, y = MUG_OFFSET
    p = A([*xy, TABLE + 0.047]) + [x + 0.010, -y, 0]
    sim.move("right", p + [0, -0.058, 0.10], IDENTITY, OPEN, 0.9, "Open the right hand")
    sim.move(
        "right", p + [0, -0.048, 0.026], IDENTITY, sec=0.9, action="Lower the hand beside the mug"
    )
    sim.move("right", p, IDENTITY, sec=0.9, action="Position the fingers around the mug")
    return p


def lift_cup(sim, height=0.082):
    """Close the Dex3 and hold the target height through contact forces."""
    p = sim.pose("right")[0]
    sim.move("right", hand=0.77 * CLOSE, sec=0.9, action="Close all three fingers")
    sim.move("right", p + [0, 0, height], IDENTITY, sec=0.9, action="Lift the mug")
    sim.wait(0.6, "Hold the mug steady")


def pick_cup(sim, xy, height=0.082):
    reach_cup(sim, xy)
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
