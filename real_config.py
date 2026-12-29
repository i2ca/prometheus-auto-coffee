"""Private, sensor-specific configuration for the physical station."""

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
    if (not isinstance(hand, dict) or not bench.prometheus_mug
            or hand.get("validated_for_lifting") is not True
            or hand.get("hand") != "right Dex3" or hand.get("passive_joint") != 20
            or bench.contact_kpa != limits.contact.validated_kpa
            or any(hand.get(key) != getattr(bench, key) for key in BENCH_FIELDS)):
        raise ValueError("Missing matching right Dex3 lift confirmation for the empty Prometheus mug")
    camera = json.loads((LOCAL_CONFIG / "head-d435i.json").read_text())
    if (not isinstance(camera, dict) or camera.get("sensor") != "D435i"
            or camera.get("serial") != "327122071538"
            or camera.get("mount_source") != "operator_calibration"
            or camera.get("depth_aligned_to_color") is not True
            or camera.get("depth_scale_m") != 0.001):
        raise ValueError("The trial needs the measured Prometheus D435i profile with aligned depth")
    return bench


def planning_issues(args, frame, telemetry, *, notes=None):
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
    trial = args.execute and getattr(args, "pickup", False)
    if notes is not None and frame.sensor == "D435i" and not args.execute:
        notes.append("Pickup planning only in this session.")
    if frame.sensor == "Unknown":
        issues.append("Unknown head camera profile")
    elif trial and (frame.sensor != "D435i" or not frame.depth_png):
        issues.append("The physical trial needs a live D435i image with raw depth")
    elif args.execute and not trial and frame.sensor != "ZED":
        issues.append("D435i supports Shadow mode only")
    else:
        path = camera_path(args, frame.sensor)
        if not path.is_file():
            issues.append(f"Missing {frame.sensor} calibration")
        else:
            try:
                if frame.sensor == "D435i":
                    nominal = projection.d435i_uses_nominal_mount(path, frame)
                    if trial and nominal:
                        issues.append("The physical trial requires a measured camera mount")
                    if notes is not None:
                        notes.append("The camera mount comes from the URDF. Verify X, Y, Z independently."
                                     if nominal else
                                     "Camera mount from the calibration file. Verify X, Y, Z independently.")
                else:
                    projection.read_zed(path)
            except (ValueError, OSError, OverflowError) as exc:
                issues.append(str(exc))
    return issues


def projector(args, q, frame):
    if frame.sensor == "D435i" and (not args.execute or getattr(args, "pickup", False)):
        return projection.load_d435i(camera_path(args, "D435i"), q, frame)
    return projection.load_camera(camera_path(args, "ZED"), q, frame)
