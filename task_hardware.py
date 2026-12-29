"""Observe externally completed tasks on Prometheus. No actuator or pose commands."""

import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from mug_depth import _depth_mm
from real_projection import d435i_matrix
from robot_limits import limits
from task_machine import KEYS, TASKS, Blocked

_FORMAT = "prometheus-observation/1"
# Use the pose-drift limits in real_motion.unchanged for both live samples and
# resume comparisons. These are comparison tolerances, never motor targets.
# Left hand slots 22:29 have no feedback in the physical bridge.
_PARTS = {
    "legs": (slice(0, 12), "leg_drift_rad"),
    "waist": (slice(12, 15), "waist_drift_rad"),
    "left_arm": (slice(15, 22), "upper_body_drift_rad"),
    "right_arm": (slice(29, 36), "upper_body_drift_rad"),
    "right_hand": (slice(36, 43), "upper_body_drift_rad"),
    "imu_rpy": (slice(0, 3), "imu_drift_rad"),
}


def _vector(values, length):
    if isinstance(values, list) and any(type(x) not in (int, float) for x in values):
        raise ValueError("Non-numeric reference angle")
    array = np.asarray(values)
    if (
        array.shape != (length,)
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
        or np.max(np.abs(array)) > 2 * math.pi
    ):
        raise ValueError("Invalid joint or inertial readings")
    return array.astype(float)


def _compare(previous, current):
    if current["camera_time"] <= previous["camera_time"] or current["depth"] == previous["depth"]:
        raise Blocked("Repeated RGB-D observation. Check the head stream and clocks.")
    if current["camera"] != previous["camera"]:
        raise Blocked("The D435i profile changed. Check the station.")
    for key, (_, field) in _PARTS.items():
        limit = getattr(limits.capture, field)
        delta = np.max(np.abs(np.subtract(previous["pose_rad"][key], current["pose_rad"][key])))
        if delta > limit:
            raise Blocked(f"Measured {key} differs by {delta:.3f} rad (limit {limit:g}).")


def _measure(frame, state):
    telemetry = limits.telemetry
    if (
        not math.isfinite(frame.timestamp)
        or not -telemetry.clock_lead_s <= time.time() - frame.timestamp <= telemetry.camera_age_s
        or not 0 <= time.monotonic() - frame.received <= telemetry.camera_age_s
        or not 0 <= time.monotonic() - state.hand_time < telemetry.hand_age_s
    ):
        raise Blocked("Missing fresh camera or joint feedback.")
    k = d435i_matrix(frame)
    depth = _depth_mm(frame.depth_png)
    near, far = limits.depth.range_mm
    if frame.rgb.dtype != np.uint8 or not np.any((depth > near) & (depth < far)):
        raise Blocked("No usable D435i RGB-D samples.")
    q, dq, imu = _vector(state.q, 43), _vector(state.dq, 43), _vector(state.rpy, 3)
    if (
        np.max(np.abs(dq[:36])) > limits.posture.upper_body_speed_rad_s
        or np.max(np.abs(dq[36:])) > limits.posture.initial_finger_speed_rad_s
        or np.max(np.abs(imu[:2])) > limits.posture.base_tilt_rad
    ):
        raise Blocked("The measured pose is moving or the base is tilted.")
    if type(state.panic) is not bool or not (state.panic or state.gpio_ok is True):
        raise Blocked("Check the stop circuit locally. No commands sent.")
    return {
        "camera_time": frame.timestamp,
        "camera": hashlib.sha256(k.tobytes()).hexdigest(),
        "depth": hashlib.sha256(depth.tobytes()).hexdigest(),
        "stop_latched": state.panic,
        "pose_rad": {
            name: (imu if name == "imu_rpy" else q[part]).tolist()
            for name, (part, _) in _PARTS.items()
        },
    }


def _observe(robot, *, latched=False):
    """Require two fresh RGB-D and Dex3 samples after the operator's click."""
    after = time.monotonic()
    deadline = after + limits.station.observation_timeout_s
    first = None
    while time.monotonic() < deadline:
        try:
            frame = robot.camera.latest()
            state = robot.body.telemetry()
            if latched and not state.panic:
                raise Blocked("A confirmed stop is required for the supervised observation.")
            if min(frame.received, state.hand_time) > after:
                current = _measure(frame, state)
                if first is None:
                    first = current
                    after = time.monotonic() + limits.station.observation_gap_s
                else:
                    if current["stop_latched"] != first["stop_latched"]:
                        raise Blocked("Stop status changed during observation.")
                    _compare(first, current)
                    return current
        except Blocked:
            raise
        except (AttributeError, RuntimeError, ValueError, TypeError, OverflowError) as exc:
            raise Blocked(f"Cannot verify fresh physical feedback. {exc}") from exc
        time.sleep(0.02)
    raise Blocked("No fresh pair of camera and joint readings. Check the physical streams.")


def _checksum(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(folder, robot, task, observation, source):
    path = Path(folder) / "checkpoints" / f"{task.number:02d}-{task.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = dict(
        format=_FORMAT,
        backend="real",
        station=robot.label,
        task=task.id,
        source=source,
        observation=observation,
    )
    data["sha256"] = _checksum(data)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        temporary = Path(out.name)
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    temporary.replace(path)
    return path


def save_pickup_reference(robot, folder):
    """Record a stationary measurement *after* the supervised physical stop."""
    if robot.backend != "real":
        raise Blocked("A physical reference requires Prometheus telemetry.")
    observation = _observe(robot, latched=True)
    return _write(folder, robot, TASKS[0], observation, "supervised_pickup")


def _read_reference(path, robot):
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise ValueError("Only a physical observation can be used on Prometheus")
        if (
            data.pop("sha256") != _checksum(data)
            or data["backend"] != "real"
            or data["station"] != robot.label
            or data["task"] not in KEYS
            or data["source"] not in ("operator", "supervised_pickup")
            or (data["source"] == "supervised_pickup" and data["task"] != TASKS[0].id)
        ):
            raise ValueError("Damaged reference or mismatched station")
        sample = data["observation"]
        stamp = sample["camera_time"]
        if (
            type(stamp) not in (int, float)
            or not 0 < stamp <= time.time() + limits.telemetry.clock_lead_s
            or type(sample["stop_latched"]) is not bool
            or sample["pose_rad"].keys() != _PARTS.keys()
            or any(len(bytes.fromhex(sample[k])) != 32 for k in ("camera", "depth"))
        ):
            raise ValueError("Invalid physical observation")
        for name, (part, _) in _PARTS.items():
            _vector(sample["pose_rad"][name], part.stop - part.start)
        return data["task"], sample
    except (KeyError, TypeError, AttributeError, ValueError, OSError, OverflowError) as exc:
        raise Blocked(f"Invalid physical reference {path}. {exc}") from exc


class HardwareTasks:
    """Manual observations only. Each boundary requires its own witness and live sensor check."""

    def __init__(self, robot, folder, resume, confirm):
        if robot.backend != "real" or robot.body.writable or robot.body.armed:
            raise Blocked("Physical observation requires a read-only Prometheus bridge.")
        self.robot, self.folder, self.confirm = robot, folder, confirm
        self.after, self.reference = _read_reference(resume, robot) if resume else (None, None)
        self.resuming = resume is not None
        self.entry = self.result = self.witness = None

    def metrics(self):
        try:
            state = self.robot.body.telemetry()
            return {
                "Bridge": "Read only",
                "Stop": "Latched" if state.panic else "Clear",
                "Mode": str(state.mode),
                "Motor status": state.thermal_block or "Available",
            }
        except RuntimeError as exc:
            return {"Bridge": "Read only", "Feedback": str(exc)}

    def _attest(self, path, text):
        if self.confirm(path, text) is False:
            raise Blocked("The local operator declined the observation.")

    def check(self, task, *, before):
        if before:
            if self.resuming and self.after != task.predecessor:
                raise Blocked("The physical reference must match the preceding task.")
            self._attest(
                "/api/check-entry", "I checked the actual starting condition. " + task.requirement
            )
            current = _observe(self.robot)
            # If an intermediate task is disabled, an external operator supplies
            # its outcome. The older pose no longer represents this boundary.
            if self.reference and self.after == task.predecessor:
                _compare(self.reference, current)
            self.entry = (task.id, current)
        else:
            if self.witness != task.id:
                raise Blocked("No independent external completion was confirmed.")
            self.witness = None
            result = _observe(self.robot)
            previous = self.entry[1]
            if (
                result["camera_time"] <= previous["camera_time"]
                or result["depth"] == previous["depth"]
                or result["camera"] != previous["camera"]
            ):
                raise Blocked("External completion requires fresh matching RGB-D evidence.")
            self.result = (task.id, result)
            self.entry = None

    def perform(self, task):
        if not self.entry or self.entry[0] != task.id or self.witness is not None:
            raise Blocked("First verify the measured starting condition.")
        self._attest("/api/confirm-external", "I witnessed the external result. " + task.result)
        self.witness = task.id

    def commit(self, task):
        if not self.result or self.result[0] != task.id:
            raise Blocked("Missing verified external observation.")
        _write(self.folder, self.robot, task, self.result[1], "operator")
        self.after, self.reference = self.result
        self.resuming = False
        self.result = None
