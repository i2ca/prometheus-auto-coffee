"""Numeric defaults for independent profiles and the shared pickup station.

The launcher resolves a complete profile before opening any devices. Groups
are immutable during the session and are shared with the I/O worker threads.
"""

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Posture:
    base_tilt_rad: float = 0.075
    waist_rad: float = 0.055
    upper_body_speed_rad_s: float = 0.15
    initial_right_rad: tuple[float, ...] = (0.15, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14)
    initial_left_rad: float = 0.14
    initial_finger_speed_rad_s: float = 0.18
    rest_rad: float = 0.14
    shadow_rest_rad: float = 0.3
    shadow_finger_speed_rad_s: float = 0.15
    recording_rad: float = 0.14
    hand_margin_rad: float = 0.1
    finger_opening_rad: float = 0.25
    preset_http_timeout_s: float = 2.0
    preset_timeout_s: float = 120.0


@dataclass(frozen=True)
class Capture:
    waist_drift_rad: float = 0.008
    imu_drift_rad: float = 0.01
    upper_body_drift_rad: float = 0.04
    leg_drift_rad: float = 0.025


@dataclass(frozen=True)
class Workspace:
    table_z_m: tuple[float, ...] = (-0.1, 0.02)
    shadow_max_table_z_m: float = 0.06
    level_table_z_m: tuple[float, ...] = (-0.1, 0.06)
    min_table_normal_z: float = 0.99
    planned_clearance_m: float = 0.012
    measured_clearance_m: float = 0.007

    @property
    def preflight_clearance_m(self):
        """Do not approve a target that the feedback monitor would reject."""
        return max(self.planned_clearance_m, self.measured_clearance_m)


@dataclass(frozen=True)
class Motion:
    pickup_side_offset_mm: float = 68.0
    pose_seconds: tuple[float, ...] = (0.9, 1.08)
    duration_s: float = 45.0
    arm_speed_rad_s: float = 0.19
    hand_speed_rad_s: float = 0.75
    min_shadow_transition_s: float = 1.0
    min_hold_s: float = 1.0
    reach_interval_fraction: float = 0.8
    ik_position_error_m: float = 0.001
    ik_rotation_error: float = 0.01
    segment_timeout_margin_s: float = 2.0
    max_step_s: float = 0.025
    left_arm_drift_rad: float = 0.04
    waist_drift_rad: float = 0.035
    imu_drift_rad: float = 0.04
    leg_drift_rad: float = 0.08
    arm_settle_rad: float = 0.035


@dataclass(frozen=True)
class Contact:
    baseline_window_s: float = 0.55
    baseline_samples: int = 5
    baseline_hand_error_rad: float = 0.14
    sustained_samples: int = 4
    sustained_s: float = 0.25
    channel_min_pa: float = 50000.0
    validated_kpa: float = 1.922


@dataclass(frozen=True)
class Motor:
    arm_min_rad: tuple[float, ...] = (
        -3.0892,
        -2.2515,
        -2.618,
        -1.0472,
        -1.97222,
        -1.61443,
        -1.61443,
    )
    arm_max_rad: tuple[float, ...] = (2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443)
    hand_min_rad: tuple[float, ...] = (0, -0.92, -1.74, 0, 0, 0, 0)
    hand_max_rad: tuple[float, ...] = (0, 0.724312, 0, 1.57, 1.74, 1.57, 1.74)
    hand_closure_fraction: float = 0.85
    handle_closure_fraction: float = 1.0
    arm_speed_rad_s: float = 0.25
    hand_speed_rad_s: float = 1.0
    max_step_s: float = 0.05
    hand_tracking_rad: float = 0.25
    gravity_nm: tuple[float, ...] = (10, 10, 10, 10, 3, 3, 3)


@dataclass(frozen=True)
class Station:
    plan_ttl_s: float = 30.0
    preset_dispatch_s: float = 2.0
    heartbeat_lease_s: float = 0.5
    new_image_timeout_s: float = 1.2
    new_depth_timeout_s: float = 0.8
    rgb_depth_delta_mm: float = 15.0
    measured_height_mm: tuple[float, ...] = (-200, 200)
    height_agreement_mm: float = 4.0
    offset_drift_mm: float = 4.0
    height_drift_mm: float = 4.0
    depth_drift_mm: float = 4.0
    rim_drift_mm: float = 4.0
    observation_timeout_s: float = 1.0
    observation_gap_s: float = 0.1


@dataclass(frozen=True)
class Console:
    state_age_ms: int = 480
    frame_age_ms: int = 400
    request_timeout_ms: int = 350


@dataclass(frozen=True)
class Telemetry:
    camera_age_s: float = 0.5
    body_age_s: float = 0.2
    hand_age_s: float = 0.2
    mode_age_s: float = 1.25
    panic_age_s: float = 0.2
    clock_lead_s: float = 0.1


@dataclass(frozen=True)
class Bridge:
    command_silence_s: float = 0.1
    right_arm_tracking_rad: float = 0.15
    stop_ack_s: float = 0.45


@dataclass(frozen=True)
class Thermal:
    casing_warning_c: float = 60.0
    casing_limit_c: float = 75.0
    winding_limit_c: float = 90.0
    average_error_c: float = 1.0
    max_age_s: float = 1.0
    panel_timeout_s: float = 0.5


@dataclass(frozen=True)
class Vision:
    min_confidence: int = 75
    max_observations: int = 3
    approach_max_age_s: float = 10.0
    max_mount_distance_m: float = 1.0
    max_waist_rad: tuple[float, ...] = (2.618, 0.52, 0.52)
    edge_threshold: int = 9
    min_support: float = 0.8
    min_score: float = 0.6
    min_score_gap: float = 0.1
    shadow_min_support: float = 0.3
    shadow_min_score: float = 0.2
    shadow_min_score_gap: float = 0.04
    max_seed_delta_m: float = 0.024
    rival_distance_m: float = 0.005


@dataclass(frozen=True)
class Mug:
    min_height_m: float = 0.085
    shadow_min_height_m: float = 0.083
    max_height_m: float = 0.095
    min_diameter_m: float = 0.078
    shadow_min_diameter_m: float = 0.07
    max_diameter_m: float = 0.082


@dataclass(frozen=True)
class Depth:
    range_mm: tuple[float, ...] = (150, 2500)
    height_bands: tuple[float, ...] = (0.12, 0.37, 0.63, 0.88)
    seed_wall_tolerance_m: float = 0.025
    max_seed_delta_m: float = 0.02
    rival_distance_m: float = 0.007
    rival_score_ratio: float = 0.88
    fit_tolerance_m: float = 0.005
    inlier_tolerance_m: float = 0.004
    min_samples: int = 48
    min_inlier_fraction: float = 0.45
    min_samples_per_band: int = 8
    min_samples_per_bin: int = 3
    min_occupied_bins: int = 7
    min_arc_deg: float = 60.0
    max_rms_mm: float = 2.0


@dataclass(frozen=True)
class TableFit:
    exclude_radius_px: int = 70
    x_range_m: tuple[float, ...] = (0.14, 0.68)
    max_abs_y_m: float = 0.4
    z_range_m: tuple[float, ...] = (-0.18, 0.16)
    min_samples: int = 3000
    max_slope: float = 0.2
    inlier_tolerances_m: tuple[float, ...] = (0.012, 0.008, 0.006)
    min_inlier_fraction: float = 0.5
    min_ray_descent: float = 0.1
    support_ring_m: tuple[float, ...] = (0.07, 0.155)
    support_tolerance_m: float = 0.008
    min_support_samples: int = 400
    min_support_fraction: float = 0.45
    min_support_sectors: int = 8
    min_up_z: float = 0.95


@dataclass(frozen=True)
class ProcessTiming:
    heat_wait_s: float = 270.0
    drain_wait_s: float = 8.0


@dataclass
class RobotLimits:
    posture: Posture = Posture()
    capture: Capture = Capture()
    workspace: Workspace = Workspace()
    motion: Motion = Motion()
    process: ProcessTiming = ProcessTiming()
    contact: Contact = Contact()
    motor: Motor = Motor()
    station: Station = Station()
    console: Console = Console()
    telemetry: Telemetry = Telemetry()
    bridge: Bridge = Bridge()
    thermal: Thermal = Thermal()
    vision: Vision = Vision()
    mug: Mug = Mug()
    depth: Depth = Depth()
    table_fit: TableFit = TableFit()


limits = RobotLimits()


def as_profile(settings):
    """Use ordinary lists at the YAML boundary and immutable vectors during a run."""
    return {
        name: {k: list(v) if isinstance(v, tuple) else v for k, v in group.items()}
        for name, group in asdict(settings).items()
    }


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _checked(path, value, default):
    if isinstance(default, tuple):
        if (
            not isinstance(value, list)
            or len(value) != len(default)
            or not all(map(_number, value))
        ):
            raise ValueError(f"{path}: expected {len(default)} finite numbers")
        if len(default) == 2 and value[0] > value[1]:
            raise ValueError(f"{path}: expected [minimum, maximum]")
        if path == "limits.depth.height_bands" and any(a >= b for a, b in zip(value, value[1:])):
            raise ValueError(f"{path}: expected increasing band edges")
        if path == "limits.motion.pose_seconds" and value[0] <= 0:
            raise ValueError(f"{path}: durations must be positive")
        if (
            path
            in {
                "limits.posture.initial_right_rad",
                "limits.motor.gravity_nm",
                "limits.vision.max_waist_rad",
                "limits.table_fit.inlier_tolerances_m",
                "limits.depth.range_mm",
                "limits.table_fit.support_ring_m",
                "limits.depth.height_bands",
            }
            and min(value) < 0
        ):
            raise ValueError(f"{path}: expected nonnegative values")
        return tuple(value)
    if not _number(value) or (type(default) is int and type(value) is not int):
        raise ValueError(f"{path}: expected a finite {type(default).__name__}")
    if path.endswith("_closure_fraction") and value > 1:
        raise ValueError(f"{path}: cannot exceed the configured joint range")
    if value < 0 and path != "limits.workspace.shadow_max_table_z_m":
        raise ValueError(f"{path}: expected a nonnegative value")
    if value == 0 and (
        path.endswith(("_speed_rad_s", "_timeout_ms", "_timeout_s"))
        or path
        in (
            "limits.contact.validated_kpa",
            "limits.vision.max_observations",
            "limits.telemetry.camera_age_s",
        )
        or path.endswith(("_samples", "_per_band", "_per_bin"))
    ):
        raise ValueError(f"{path}: expected a positive value")
    return value


def resolve_limits(overrides):
    """Merge individual fields against the same defaults for every fresh profile."""
    if not isinstance(overrides, dict):
        raise ValueError("Expected a mapping for limits")
    result = RobotLimits()
    for name, values in overrides.items():
        if name not in vars(result):
            raise ValueError(f"Unknown option limits.{name}")
        if not isinstance(values, dict):
            raise ValueError(f"Expected a mapping for limits.{name}")
        group = getattr(result, name)
        defaults = vars(group)
        clean = {}
        for key, value in values.items():
            path = f"limits.{name}.{key}"
            if key not in defaults:
                raise ValueError(f"Unknown option {path}")
            clean[key] = _checked(path, value, defaults[key])
        setattr(result, name, type(group)(**clean))
    for part in ("arm", "hand"):
        lower = getattr(result.motor, part + "_min_rad")
        upper = getattr(result.motor, part + "_max_rad")
        if any(lo > hi for lo, hi in zip(lower, upper, strict=True)):
            raise ValueError(f"limits.motor.{part}_min_rad exceeds the corresponding maximum")
    for name, seconds in vars(result.process).items():
        if not 0 < seconds <= 360:
            raise ValueError(f"limits.process.{name} must be positive and at most 360 seconds")
    for dimension in ("diameter_m", "height_m"):
        low = getattr(result.mug, "min_" + dimension)
        shadow = getattr(result.mug, "shadow_min_" + dimension)
        if max(low, shadow) > getattr(result.mug, "max_" + dimension):
            raise ValueError(f"limits.mug: inverted {dimension} range")
    return result


@contextmanager
def session_limits(profile):
    """One station owns the process. Install all groups before starting its workers."""
    current = resolve_limits(profile)
    previous = vars(limits).copy()
    vars(limits).update(vars(current))
    try:
        yield
    finally:
        vars(limits).update(previous)
