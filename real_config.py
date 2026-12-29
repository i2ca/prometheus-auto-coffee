"""Shared camera and bench checks, with private physical profiles kept local."""

import json
from pathlib import Path

import real_projection as projection
from real_motion import BENCH_FIELDS, BenchSetup
from robot_limits import limits

LOCAL_CONFIG = Path(__file__).resolve().parent / "config" / "local"


def default_bench():
    """An absent or unfinished template permits pixel observations only."""
    path = LOCAL_CONFIG / "bench.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if (
        isinstance(data, dict)
        and data.keys() - {"shadow_contact_kpa"} == BENCH_FIELDS
        and any(data[k] is None for k in BENCH_FIELDS - {"contact_kpa"})
    ):
        return None
    return BenchSetup.load(path, observation=True)


def camera_path(args, sensor):
    if args.calibration is not None:
        return args.calibration
    return LOCAL_CONFIG / {"D435i": "head-d435i.json", "ZED": "head-zed.json"}[sensor]


def trial_bench():
    """Match the operator's lift confirmation to this one physical setup."""
    bench = BenchSetup.load(LOCAL_CONFIG / "bench.json")
    hand = json.loads((LOCAL_CONFIG / "dex3-contact.json").read_text())
    camera = json.loads((LOCAL_CONFIG / "head-d435i.json").read_text())
    validate_trial_profile(
        bench, hand, camera, serial="327122071538", mount_source="operator_calibration"
    )
    return bench


def instrument_source(host):
    """Read the optional commissioning record for this physical installation."""
    path = LOCAL_CONFIG / "bench-io.json"
    if not path.exists():
        return None
    from real_bench import validate_source

    profile = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema": "prometheus-station-io/1",
        "robot_host": host,
        "head_serial": "327122071538",
        "passive_joint": 20,
        "left_dex3_hold_verified": True,
        "bench_instruments_verified": True,
        "sequence_validated_on_hardware": True,
    }
    if (not isinstance(profile, dict) or set(profile) != set(expected) | {"source"}
            or any(type(profile[k]) is not type(v) or profile[k] != v for k, v in expected.items())):
        raise ValueError("Missing or mismatched commissioning record for physical bench I/O")
    return validate_source(profile["source"])


def validate_trial_profile(bench, hand, camera, *, serial, mount_source):
    """Tie the threshold and camera provenance to the selected station fixture."""
    if (not isinstance(hand, dict) or not bench.prometheus_mug
            or hand.get("validated_for_lifting") is not True
            or hand.get("hand") != "right Dex3" or hand.get("passive_joint") != 20
            or bench.contact_kpa != limits.contact.validated_kpa
            or any(hand.get(key) != getattr(bench, key) for key in BENCH_FIELDS)):
        raise ValueError("Missing matching right Dex3 lift confirmation for the empty Prometheus mug")
    validate_motion_camera(camera, serial=serial, mount_source=mount_source)


def pose_bench():
    """Arm-only motion needs aligned calibrated depth, without a mug grip record."""
    camera = json.loads((LOCAL_CONFIG / "head-d435i.json").read_text())
    validate_motion_camera(camera, serial="327122071538", mount_source="operator_calibration")
    return BenchSetup.load(LOCAL_CONFIG / "bench.json", observation=True)


def validate_motion_camera(camera, *, serial, mount_source):
    if (not isinstance(camera, dict) or camera.get("sensor") != "D435i"
            or camera.get("serial") != serial
            or camera.get("mount_source") != mount_source
            or camera.get("depth_aligned_to_color") is not True
            or camera.get("depth_scale_m") != 0.001):
        raise ValueError("The trial needs the measured Prometheus D435i profile with aligned depth")


def _check_profile(args, frame):
    path = camera_path(args, frame.sensor)
    if not path.is_file():
        raise ValueError(f"Missing {frame.sensor} calibration")
    if frame.sensor == "D435i":
        return projection.d435i_uses_nominal_mount(path, frame)
    projection.read_zed(path)
    return False


def planning_issues(args, frame, telemetry, *, notes=None, check_profile=_check_profile):
    """Separate pixel-only blockers from notices that still allow projection."""
    issues = []
    if not telemetry:
        issues.append("Missing v3 telemetry")
    if args.bench is None:
        issues.append("Missing bench measurements")
    elif notes is not None:
        bench = args.bench
        if not bench.supports_geometry(shadow=False):
            notes.append("Measured table and mug support an approach preview only. Finger closure is unverified.")
        if bench.shadow_contact_kpa is not None:
            notes.append(f"Dex3 candidate {bench.shadow_contact_kpa:g} kPa for Shadow planning only.")
        elif bench.contact_kpa is None:
            notes.append("Path planning requires a validated Dex3 contact threshold.")
    if notes is not None and frame.sensor == "D435i" and not args.execute:
        notes.append("Motion planning only in this session.")
    if frame.sensor == "Unknown":
        issues.append("Unknown head camera profile")
    elif args.execute and (frame.sensor != "D435i" or not getattr(frame, "depth_png", None)):
        issues.append("The trial needs a live D435i image with raw depth")
    else:
        try:
            nominal = check_profile(args, frame)
            if args.execute and nominal:
                issues.append("The trial requires a measured camera mount")
            if notes is not None and frame.sensor == "D435i":
                notes.append("The camera mount comes from the URDF. Verify X, Y, Z independently."
                             if nominal else
                             "Calibrated camera mount. Verify X, Y, Z independently.")
        except (ValueError, OSError, OverflowError) as exc:
            issues.append(str(exc))
    return issues


def projector(args, q, frame):
    if frame.sensor == "D435i":
        camera = projection.load_d435i(camera_path(args, "D435i"), q, frame)
        if args.execute and camera.nominal_mount:
            raise ValueError("The trial requires a measured camera mount")
        return camera
    if args.execute:
        raise ValueError("Execution requires a calibrated D435i image")
    return projection.load_camera(camera_path(args, "ZED"), q, frame)
