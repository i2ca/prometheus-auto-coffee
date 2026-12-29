"""The pickup controller's only port to the robot.

The operator selects the adapter once at startup. The controller receives sensor
samples and calibration, never the dynamics model, object coordinates or a
network address. Actuator sends belong to the controller thread.
"""

import ipaddress
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np

import initial_pose
import real_config
from real_bridge import Bridge
from real_camera import RealCamera
from real_motion import BenchSetup
from robot_signals import Frame, State


class Head(Protocol):
    def latest(self) -> Frame: ...
    def status(self) -> dict: ...


class Body(Protocol):
    @property
    def armed(self) -> bool: ...
    @property
    def stop_connected(self) -> bool: ...
    def read(self) -> State: ...
    def telemetry(self) -> State: ...
    def arm(self) -> State: ...
    def send(self, arm: np.ndarray, hand: np.ndarray, *, gravity: np.ndarray) -> State: ...
    def request_stop(self) -> None: ...
    def stop(self) -> bool: ...


@dataclass(frozen=True)
class Observation:
    frame: Frame
    state: State | None


class RobotIO:
    backend: str
    label: str
    presets = None

    def __init__(self, camera: Head, body: Body):
        self.camera = camera
        self.body = body

    def observe(self) -> Observation:
        # Camera observation remains useful if joint telemetry drops out.
        # A missing state can never yield a motion plan.
        frame = self.camera.latest()
        try:
            state = self.body.read()
        except RuntimeError:
            state = None
        return Observation(frame, state)

    def projector(self, q, frame):
        raise NotImplementedError

    def planning_issues(self, frame, telemetry, *, notes=None):
        raise NotImplementedError


class PrometheusIO(RobotIO):
    backend = "real"
    presets = initial_pose

    def __init__(self, camera, body, args):
        super().__init__(camera, body)
        self.label = args.robot_host
        self.args = args

    def projector(self, q, frame):
        return real_config.projector(self.args, q, frame)

    def planning_issues(self, frame, telemetry, *, notes=None):
        return real_config.planning_issues(self.args, frame, telemetry, notes=notes)


class MuJoCoIO(RobotIO):
    backend = "sim"
    label = "MuJoCo"

    def projector(self, q, frame):
        from sim_camera import projector

        return projector(q, frame)

    def planning_issues(self, frame, telemetry, *, notes=None):
        if not telemetry:
            return ["Missing simulated joint telemetry"]
        if frame.sensor != "D435i" or not frame.depth_png:
            return ["Missing simulated RGB-D observation"]
        return []


def configure_robot(args):
    """Resolve one adapter's bench and calibration settings without connecting."""
    if args.sim:
        from sim_body import BENCH

        args.bench = BENCH
        return
    if not args.real:
        return
    host = ipaddress.IPv4Address("192.168.123.164" if args.robot_host is None else args.robot_host)
    if host.is_unspecified or host.is_multicast or host.is_reserved:
        raise ValueError("Use the unicast IPv4 address of the Jetson")
    args.robot_host = str(host)
    if args.calibration:
        args.calibration = args.calibration.expanduser()
    if args.execute and args.pickup and not args.list_stages:
        args.bench = real_config.trial_bench()
    elif args.bench:
        args.bench = BenchSetup.load(args.bench, observation=not args.execute)
    elif not args.list_stages and not args.initial_pose:
        args.bench = real_config.default_bench()


@contextmanager
def open_robot(args, directory=None):
    """Own all resources for one session. No fallback between devices."""
    if args.real == args.sim:
        raise ValueError("Select exactly one robot")
    with ExitStack() as stack:
        if args.sim:
            from sim_body import DEFAULT_XY, SimBody, audit_mug
            from sim_camera import SimCamera

            body = SimBody(args.cup or DEFAULT_XY, writable=args.execute)
            stack.callback(body.close)
            if directory is not None and args.execute:
                stack.enter_context(audit_mug(body, directory))
            camera = stack.enter_context(SimCamera(body))
            yield MuJoCoIO(camera, body)
        else:
            camera = stack.enter_context(RealCamera(args.robot_host))
            body = stack.enter_context(
                Bridge(
                    args.robot_host,
                    writable=args.execute and not args.initial_pose,
                    panic_only=args.initial_pose or args.enable_poses,
                )
            )
            yield PrometheusIO(camera, body, args)
