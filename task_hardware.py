"""Observe externally completed tasks through RobotIO. No actuator or pose commands."""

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
# The common telemetry contract has no left-hand feedback in slots 22:29.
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


def _observe(robot, *, verify=None):
    """Require two fresh RGB-D and Dex3 samples after the operator's click."""
    after = time.monotonic()
    deadline = after + limits.station.observation_timeout_s
    first = None
    while time.monotonic() < deadline:
        try:
            frame = robot.camera.latest()
            state = robot.body.telemetry()
            if verify is not None and (state.panic is not False or not robot.body.armed):
                raise Blocked("The supervised hold is no longer active.")
            if min(frame.received, state.hand_time) > after:
                current = _measure(frame, state)
                if verify is not None:
                    verify(state)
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
            raise Blocked(f"Cannot verify fresh feedback. {exc}") from exc
        time.sleep(0.02)
    raise Blocked("No fresh pair of camera and joint readings. Check the sensor streams.")


def _checksum(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(folder, robot, task, observation, source):
    path = Path(folder) / "checkpoints" / f"{task.number:02d}-{task.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = dict(
        format=_FORMAT,
        backend=robot.backend,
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


def save_pickup_reference(robot, folder, *, verify):
    """Record a stationary grasp while the original controller is still active."""
    if not callable(verify):
        raise Blocked("Grip verification is required during the hold.")
    observation = _observe(robot, verify=verify)
    return _write(folder, robot, TASKS[0], observation, "supervised_hold")


def save_task_reference(robot, folder, task, *, verify):
    """Capture fresh, stationary RGB-D and joint evidence during active control."""
    observation = _observe(robot, verify=verify)
    return _write(folder, robot, task, observation, "instrumented_hold")


def _read_reference(path, robot, *, handoff=False):
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise ValueError("Expected a robot observation checkpoint")
        if (
            data.pop("sha256") != _checksum(data)
            or data["backend"] != robot.backend
            or data["station"] != robot.label
            or data["task"] not in KEYS
            or data["source"] not in ("operator", "supervised_pickup", "supervised_hold", "instrumented_hold")
            or (data["source"].startswith("supervised") and data["task"] != TASKS[0].id)
        ):
            raise ValueError("Damaged reference or mismatched backend or station")
        if handoff and data["source"] != "supervised_pickup":
            raise ValueError("A handoff requires a supervised lift reference")
        sample = data["observation"]
        stamp = sample["camera_time"]
        if (
            type(stamp) not in (int, float)
            or not 0 < stamp <= time.time() + limits.telemetry.clock_lead_s
            or type(sample["stop_latched"]) is not bool
            # Historical supervised records were taken only after a stop.
            or (data["source"] == "supervised_pickup" and not sample["stop_latched"])
            or (data["source"] in ("supervised_hold", "instrumented_hold") and sample["stop_latched"])
            or sample["pose_rad"].keys() != _PARTS.keys()
            or any(len(bytes.fromhex(sample[k])) != 32 for k in ("camera", "depth"))
        ):
            raise ValueError("Invalid robot observation")
        for name, (part, _) in _PARTS.items():
            _vector(sample["pose_rad"][name], part.stop - part.start)
        return data["task"], sample
    except (KeyError, TypeError, AttributeError, ValueError, OSError, OverflowError) as exc:
        raise Blocked(f"Invalid observation reference {path}. {exc}") from exc


class ObservedTasks:
    """Manual observations only. Each boundary requires its own witness and live sensor check."""

    def __init__(self, robot, folder, resume, confirm):
        if robot.body.writable or robot.body.armed:
            raise Blocked("Observation requires a read-only, unarmed bridge.")
        self.robot, self.folder, self.confirm = robot, folder, confirm
        self.after, self.reference = _read_reference(resume, robot) if resume else (None, None)
        self.resuming = resume is not None
        self.entry = self.result = self.witness = None

    def continue_from(self, path):
        """Continue this run after a supervised lift, allowing disabled tasks.

        Unlike an explicit resume, this transition can skip over an externally
        supplied result. The operator must still attest the next entry condition.
        """
        if self.after is not None or self.entry is not None or self.result is not None:
            raise Blocked("A handoff requires a new observation session.")
        self.after, self.reference = _read_reference(path, self.robot, handoff=True)
        return self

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
                raise Blocked("The observation reference must match the preceding task.")
            self._attest("/api/check-entry", task.requirement)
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
        self._attest("/api/confirm-external", task.result)
        self.witness = task.id

    def commit(self, task):
        if not self.result or self.result[0] != task.id:
            raise Blocked("Missing verified external observation.")
        _write(self.folder, self.robot, task, self.result[1], "operator")
        self.after, self.reference = self.result
        self.resuming = False
        self.result = None


def check_reference(robot, path, task):
    """Compare a persisted checkpoint to current sensors without restoring state."""
    after, previous = _read_reference(path, robot)
    if after != task.predecessor:
        raise Blocked("The observation reference must match the preceding task.")
    _compare(previous, _observe(robot))
