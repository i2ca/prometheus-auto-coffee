"""The coffee controller's only port to the robot.

The operator selects the adapter once at startup. The controller receives sensor
samples and calibration, never the dynamics model, object coordinates or a
network address. Actuator sends belong to the controller thread.
"""

import ipaddress
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import numpy as np

import initial_pose
import real_config
from real_bridge import Bridge
from real_camera import RealCamera
from real_motion import BenchSetup
from robot_signals import Frame, State
from simulators import backend_id, simulator


class Head(Protocol):
    def latest(self) -> Frame: ...
    def status(self) -> dict: ...


class Body(Protocol):
    writable: bool

    @property
    def armed(self) -> bool: ...
    @property
    def stop_connected(self) -> bool: ...
    def read(self) -> State: ...
    def telemetry(self) -> State: ...
    @property
    def pose_active(self) -> bool: ...
    def begin_pose(self) -> State: ...
    def send_pose(self, arms: np.ndarray, *, gravity: np.ndarray) -> State: ...
    def release_pose(self) -> None: ...
    def arm(self) -> State: ...
    def send(self, arm: np.ndarray, hand: np.ndarray, *, gravity: np.ndarray) -> State: ...
    def request_stop(self) -> None: ...
    def stop(self) -> bool: ...


@dataclass(frozen=True)
class Observation:
    frame: Frame
    state: State | None


@dataclass(frozen=True)
class ControllerSettings:
    """Only measured bench data, session identity and supervision options."""

    backend: str
    bench: BenchSetup | None
    guide: bool
    review: bool
    execute: bool
    enable_poses: bool
    level_table: bool


def controller_settings(args):
    return ControllerSettings(
        backend=args.backend,
        bench=args.bench,
        guide=args.guide,
        review=args.review,
        execute=args.execute,
        enable_poses=args.enable_poses,
        level_table=args.level_table,
    )


class _TelemetryOnly:
    """No command channel or arm operation is exposed after the handoff."""

    armed = writable = stop_connected = pose_active = False

    def __init__(self, body):
        self.read = self.telemetry = body.telemetry


class BenchPort(Protocol):
    """Optional instrumented bench and bilateral command transport."""

    def connect_bench(self) -> None: ...
    def instruments(self) -> dict: ...
    def send_sequence(
        self, target: np.ndarray, *, gravity: np.ndarray, handle: bool = False
    ) -> State: ...


class RobotIO:
    backend: str
    label: str
    presets = None
    bench_port: BenchPort | None = None
    requires_lift_review = False
    sequence_block = "This I/O adapter lacks bilateral control and bench instruments."

    def diagnostics(self):
        return {}

    def __init__(self, camera: Head, body: Body):
        self.camera = camera
        self.body = body

    def read_only(self):
        """Retire the command port without resetting sensors, pose or latch."""
        if self.body.telemetry().panic is not True:
            raise RuntimeError("A confirmed stop is required before observation.")
        self.body = _TelemetryOnly(self.body)
        self.bench_port = None
        self.presets = None
        return self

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
    requires_lift_review = True
    sequence_block = (
        "No verified bench measurements. Camera and hand feedback cannot confirm "
        "stand support, automatic heater cutoff or liquid flow. Further motion is blocked."
    )

    def __init__(self, camera, body, args):
        super().__init__(camera, body)
        self.label = args.robot_host
        self._args = SimpleNamespace(
            bench=args.bench, calibration=args.calibration, execute=args.execute
        )
        if args.enable_poses or args.execute:
            self.presets = initial_pose.Presets()
        if args.execute and getattr(args, "instrument_source", None) is not None:
            self.bench_port = body

    def diagnostics(self):
        """Report sensor availability separately from permission to command."""
        try:
            left = self.body.left_hand().tolist()
        except (AttributeError, RuntimeError):
            left = None
        return dict(
            left_rad=left,
            bench_status=(
                "Not commissioned" if self.bench_port is None else
                "Live" if self.body.bench_ready else "Waiting for valid instruments and both hands"
            ),
        )

    def projector(self, q, frame):
        return real_config.projector(self._args, q, frame)

    def planning_issues(self, frame, telemetry, *, notes=None):
        issues = real_config.planning_issues(self._args, frame, telemetry, notes=notes)
        if self.bench_port is not None and not self.body.bench_ready:
            issues.append("Waiting for fresh bench instruments and both Dex3 hands.")
        return issues


def _check_sim_profile(args, frame):
    from real_projection import validate_d435i
    from sim_camera import CALIBRATION

    return validate_d435i(CALIBRATION, frame)[3]


class SimulatedIO(RobotIO):
    """Instrumented station with the same calibrated D435i on either simulator."""

    backend = "sim"

    def __init__(self, camera, body, args):
        super().__init__(camera, body)
        self._args = SimpleNamespace(bench=args.bench, execute=args.execute)
        if args.execute:
            self.bench_port = body
        if args.enable_poses or args.execute:
            self.presets = initial_pose.Presets()

    def projector(self, q, frame):
        from sim_camera import projector

        return projector(q, frame)

    def planning_issues(self, frame, telemetry, *, notes=None):
        return real_config.planning_issues(
            self._args, frame, telemetry, notes=notes, check_profile=_check_sim_profile
        )


class MuJoCoIO(SimulatedIO):
    label = "MuJoCo"


class IsaacSimIO(SimulatedIO):
    label = "Isaac Sim"


def settings(opts, *, execute, needs_sequence=False):
    """Resolve the selected device and this session's explicit command rights."""
    supervision = opts["supervision"]
    scene = opts["scene"]
    args = SimpleNamespace(
        backend=backend_id(opts),
        real=opts["real_robot"],
        sim=not opts["real_robot"],
        simulator=opts["simulator"],
        execute=execute,
        needs_sequence=needs_sequence,
        instrument_source=None,
        enable_poses=opts["enable-poses"],
        list_stages=opts["list-stages"],
        video=opts["video"],
        open_browser=opts["open-browser"],
        port=opts["port"],
        guide=supervision["guide"],
        review=supervision["review"],
        level_table=True,
        robot_host=opts["robot-host"],
        calibration=opts["calibration"],
        bench=opts["bench"],
        cup=scene["cup"],
        filter_xy=scene["filter-xy"],
        kettle=scene["kettle"],
    )
    if args.sim:
        args.preboiled_kettle = scene.get("preboiled-kettle", False)
        if args.simulator == "isaacsim":
            args.isaacsim = opts["isaacsim"].copy()
    configure_robot(args)
    return args


def configure_robot(args):
    """Select exactly one I/O provider without opening sockets or cameras."""
    if args.real == args.sim:
        raise ValueError("Select exactly one robot")
    if args.execute and args.enable_poses:
        raise ValueError("Pose-only supervision and execution are mutually exclusive")
    if args.sim:
        provider = simulator({"simulator": args.simulator})
        args.robot_host = args.calibration = args.bench = None
        if not args.list_stages:
            provider.configure(args)
        args._open_io = provider.open_robot
        return
    args.cup = args.filter_xy = args.kettle = None
    host = ipaddress.IPv4Address("192.168.123.164" if args.robot_host is None else args.robot_host)
    if host.is_unspecified or host.is_multicast or host.is_reserved:
        raise ValueError("Use the unicast IPv4 address of the Jetson")
    args.robot_host = str(host)
    if (args.execute or args.enable_poses) and (args.calibration is not None or args.bench is not None):
        raise ValueError("Execution requires the confirmed config/local station profiles")
    if args.calibration:
        args.calibration = Path(args.calibration).expanduser()
    if not args.list_stages:
        if args.execute:
            args.bench = real_config.trial_bench()
            if args.needs_sequence:
                args.instrument_source = real_config.instrument_source(args.robot_host)
        elif args.enable_poses:
            args.bench = real_config.pose_bench()
        elif args.bench:
            args.bench = BenchSetup.load(args.bench, observation=True)
        else:
            args.bench = real_config.default_bench()
    args._open_io = _open_prometheus


@contextmanager
def _open_prometheus(args, directory):
    with ExitStack() as stack:
        receiver = None
        if args.instrument_source is not None:
            from real_bench import BenchReceiver

            receiver = stack.enter_context(BenchReceiver(args.instrument_source))
        camera = stack.enter_context(RealCamera(args.robot_host))
        body = stack.enter_context(
            Bridge(args.robot_host, writable=args.execute, poses=args.enable_poses, bench=receiver)
        )
        yield PrometheusIO(camera, body, args)


@contextmanager
def open_robot(args, directory=None):
    """Open the configured device only. A preview cannot become a live session."""
    if args.list_stages:
        raise ValueError("An offline preview cannot open a robot")
    with args._open_io(args, directory) as robot:
        if robot.backend != args.backend:
            raise ValueError("Robot I/O does not match the selected session")
        yield robot
