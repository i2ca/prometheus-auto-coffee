"""Explicit I/O providers. Loading a profile never starts a physics engine."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Simulator:
    label: str
    configure: Callable
    open_robot: Callable
    instrumented: bool = False


def _configure_bench(args):
    from real_config import validate_motion_camera, validate_trial_profile
    from sim_body import BENCH
    from sim_camera import CALIBRATION

    # These fixture measurements are independent of the chosen validation
    # threshold. Changing a limit cannot change the calibration it checks.
    args.bench = BENCH
    if args.execute:
        validate_trial_profile(
            BENCH,
            dict(
                table_z_m=0.058,
                mug_height_m=0.083,
                mug_diameter_m=0.070,
                contact_kpa=1.922,
                hand="right Dex3",
                passive_joint=20,
                validated_for_lifting=True,
            ),
            CALIBRATION,
            serial="synthetic",
            mount_source="simulator_fixture",
        )
    elif args.enable_poses:
        validate_motion_camera(CALIBRATION, serial="synthetic", mount_source="simulator_fixture")
    if args.cup is not None and not (0.25 <= args.cup[0] <= 0.65 and abs(args.cup[1]) <= 0.40):
        raise ValueError("Place the simulated mug on the tabletop in meters")


@contextmanager
def _open_mujoco(args, directory):
    from robot_io import MuJoCoIO
    from sim_body import DEFAULT_XY, SimBody, audit_mug
    from sim_camera import SimCamera

    with ExitStack() as stack:
        body = SimBody(
            args.cup or DEFAULT_XY,
            writable=args.execute,
            poses=args.enable_poses,
            filter_xy=args.filter_xy,
            kettle=args.kettle,
            preboiled=args.preboiled_kettle,
        )
        stack.callback(body.close)
        if directory is not None and args.execute:
            stack.enter_context(audit_mug(body, directory))
        camera = stack.enter_context(SimCamera(body))
        yield MuJoCoIO(camera, body, args)


def _open_isaacsim(args, directory):
    from isaac_io import open_isaacsim

    return open_isaacsim(args, directory)


SIMULATORS = {
    "mujoco": Simulator("MuJoCo", _configure_bench, _open_mujoco, instrumented=True),
    "isaacsim": Simulator("Isaac Sim", _configure_bench, _open_isaacsim, instrumented=True),
}


def simulator(options):
    if options.get("real_robot"):
        raise ValueError("A physical run cannot load a simulator")
    key = options.get("simulator", "mujoco")
    if not isinstance(key, str) or key not in SIMULATORS:
        raise ValueError(f"Unknown simulator {key!r}. Installed: {', '.join(SIMULATORS)}")
    return SIMULATORS[key]


def device_label(options):
    """Resolve the operator-facing device name without connecting or rendering."""
    return "Prometheus" if options["real_robot"] else simulator(options).label


def backend_id(options):
    """Checkpoint identity. The station label further identifies the device."""
    return "real" if options["real_robot"] else "sim"


def supports_bench(options):
    """Preview installed capabilities. Live evidence is checked at acquisition."""
    if not options["real_robot"]:
        return simulator(options).instrumented
    # Preserve lightweight offline discovery on workstations without the SDK.
    if not (Path(__file__).parent / "config" / "local" / "bench-io.json").is_file():
        return False
    from real_config import instrument_source

    return instrument_source(options.get("robot-host") or "192.168.123.164") is not None


def execution_enabled(options, selected):
    return bool(
        options["execute"]
        and not options["resume"]
        and (selected[0].number == 1 or supports_bench(options))
    )
