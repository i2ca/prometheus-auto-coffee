"""A small, demonstration-free transfer experiment in MuJoCo only."""

import argparse
import json
from pathlib import Path
from threading import Event
from time import time_ns

import numpy as np

from cli_config import DEFAULTS
from coffee_motion import CoffeeMotion
from primitives import Capabilities
from task_policy import Goal, run_goal
from task_sim import SimTasks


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--astra",
        action="store_true",
        required=True,
        help="Send synthetic head images and simulated proprioception to Astra",
    )
    parser.parse_args()
    folder = Path("runs") / f"wrist-{time_ns()}"
    folder.mkdir(mode=0o700, parents=True)
    print(f"Logs: {folder}", flush=True)
    goal = Goal(
        "raise_wrist",
        "Raise the empty right wrist",
        "Stationary right wrist, fingers open.",
        "Raise the right wrist vertically by 25 mm from its initial measured position, "
        "within 2 mm in 3D. Keep orientation and hand unchanged. Do not touch any object.",
    )
    cancel = Event()
    with SimTasks(
        DEFAULTS | {"open-browser": False}, folder, cancel, lambda *args: None
    ) as session:
        port = WristTrial(session, goal)
        decisions = run_goal(
            goal, port, folder / "decisions", cancel, policy="astra", max_decisions=5
        )
        result = dict(
            simulation_only=True,
            demonstrations=False,
            goal=goal.result,
            decisions=decisions,
            displacement_mm=port.displacement().tolist(),
            verified=bool(port.verified()),
        )
        (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["displacement_mm"])


if __name__ == "__main__":
    main()
