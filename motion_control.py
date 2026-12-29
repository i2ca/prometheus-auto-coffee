"""Local primitive interpreter. Geometry in SI units at the motion port.

The port owns reachability, actuator limits, contact reflexes and time.
No policy, simulator, object model, transport or network imports here.
"""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from primitives import Capabilities, Command, parse_batch


class Replan(ValueError):
    """A kinematic preflight failed before execution. No actuator command was sent."""


@dataclass(frozen=True)
class Target:
    position: np.ndarray | None = None
    rotation: np.ndarray | None = None
    hand: np.ndarray | None = None
    trajectory: Callable | None = None


class MotionPort(Protocol):
    capabilities: Capabilities

    def origin(self, frame: str) -> np.ndarray:
        """Return measured XYZ in meters in the local controller frame."""

    def wrist(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Return the current wrist target, in meters and as a rotation matrix."""

    def move(self, command: Command, target: Target) -> None:
        """Apply a validated target through bounded local IK, servo and reflexes."""

    def maintain(self, command: Command) -> None:
        """Hold with feedback or detect a sensor condition within the timeout."""


def pivot(args, origin):
    """Move a tool point along a quadratic Bezier while rotating about a fixed axis."""
    p0, pc, p1, v = np.asarray(args[:12], dtype=float).reshape(4, 3) / 1000
    zero = Rotation.from_euler("xyz", args[12:15], degrees=True).as_matrix()
    axis = "xyz"[int(args[15])]
    a, b = args[16:]

    def trajectory(t):
        r = Rotation.from_euler(axis, (1 - t) * a + t * b, degrees=True).as_matrix()
        point = origin + (1 - t) ** 2 * p0 + 2 * t * (1 - t) * pc + t**2 * p1
        return point - r @ v, r @ zero

    return trajectory


def resolve_target(port: MotionPort, cmd: Command) -> Target:
    a = np.asarray(cmd.args, dtype=float)
    if cmd.op == "hand":
        return Target(hand=a)
    if cmd.op == "pose":
        p = port.origin(cmd.frame) + a[:3] / 1000
        r = Rotation.from_euler("xyz", a[3:6], degrees=True).as_matrix()
        return Target(p, r, a[6:] if a.size == 13 else None)
    if cmd.op == "shift":
        p, r = port.wrist(cmd.side)
        return Target(p + a / 1000, r)
    if cmd.op == "pivot":
        arc = pivot(cmd.args, port.origin(cmd.frame))
        p, r = port.wrist(cmd.side)
        start, ori = arc(0)
        if np.linalg.norm(start - p) > 0.005 or np.linalg.norm(ori - r) > 0.025:
            raise ValueError("Pivot would discontinuously change the wrist target")
        return Target(trajectory=arc)
    raise ValueError("No Cartesian or hand target for this operation")


def execute(port: MotionPort, raw: list[dict], cancelled, *, on_step=lambda command: None):
    """Check the whole message first, then check live conditions at each step."""
    commands = parse_batch(raw, port.capabilities)
    for cmd in commands:
        if cancelled.is_set():
            raise InterruptedError("Stopped before primitive dispatch")
        on_step(cmd)
        if cmd.op in ("wait_until", "hold"):
            port.maintain(cmd)
        else:
            port.move(cmd, resolve_target(port, cmd))
    return commands
