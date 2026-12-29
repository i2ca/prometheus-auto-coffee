"""Archived 25 mm wrist transfer experiment, replayed only in offline tests."""

import numpy as np

from coffee_motion import CoffeeMotion
from primitives import Capabilities
from task_policy import Goal

WRIST_GOAL = Goal(
    "raise_wrist",
    "Raise the empty right wrist",
    "Stationary right wrist, fingers open.",
    "Raise the right wrist vertically by 25 mm from its initial measured position, "
    "within 2 mm in 3D. Keep orientation and hand unchanged. Do not touch any object.",
)


class WristTrial(CoffeeMotion):
    """A separate objective with a reduced command set and measured completion."""

    def __init__(self, session, goal):
        super().__init__(session, goal)
        self.capabilities = Capabilities(("shift", "hold"), ("right",), ("table",), max_batch=3)
        self.initial = self.sim.pose("right", measured=True)[0]

    def displacement(self):
        return 1000 * (self.sim.pose("right", measured=True)[0] - self.initial)

    def verified(self):
        return np.linalg.norm(self.displacement() - [0, 0, 25]) <= 2

    def observe(self):
        image, feedback = super().observe()
        feedback["measured_displacement_mm"] = self.displacement().tolist()
        return image, feedback
