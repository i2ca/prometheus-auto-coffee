"""Supervised bilateral posture moves and stationary holds on the common body port."""

import queue
import threading
import time

import numpy as np

from pose_motion import ARMS, PosePlan
from real_motion import PERIOD, REST_LEFT, check_pose, right_pose, unchanged
from real_projection import d435i_matrix
from robot_limits import limits

POSES = {
    "/api/initial-pose": ("initial", "initial pose"),
    "/api/rest-pose": ("rest", "rest pose"),
}


def _frame(camera):
    frame = camera.latest()
    if frame.sensor != "D435i" or not frame.depth_png:
        raise RuntimeError("Waiting for the D435i head image and matching raw depth.")
    if not 0 <= frame.age() <= limits.telemetry.camera_age_s:
        raise RuntimeError("Stale D435i observation during posture control.")
    d435i_matrix(frame)
    return frame


def check_inputs(camera, bridge):
    if not bridge.stop_connected:
        raise RuntimeError("Waiting for the v3 stop channel. Keep the physical stop in reach.")
    state = bridge.read()
    if state.panic:
        raise RuntimeError("Stop latched. Follow the local recovery procedure.")
    if state.thermal_block:
        raise RuntimeError(state.thermal_block)
    if not state.ready:
        raise RuntimeError("Bridge interlock active. Check Loco, stop circuit and temperature.")
    if np.max(np.abs(state.dq[12:36])) > limits.posture.upper_body_speed_rad_s:
        raise RuntimeError("Wait for the upper body to be stationary.")
    _frame(camera)
    origin = right_pose(state)
    if origin == "rest":
        error = np.abs(state.q[15:22] - REST_LEFT)
        error[5] = 0
        if np.max(error) > limits.posture.rest_rad:
            raise RuntimeError("Left arm is outside the measured rest posture.")
        # From rest, retain the measured finger angles for clearance checks
        # without requiring the pickup hand posture.
    elif origin == "initial":
        check_pose(state, initial_pose=True, check_support=True)
    else:
        raise RuntimeError("Expected measured rest or initial pose.")
    return state


def preflight_pose(station, state, destination, guard):
    """Check a fresh trajectory without acquiring the arms or sending targets."""
    plan = PosePlan(state, destination, station.bench)
    frame = _frame(station.camera)
    plan.observe(state, frame, station.robot.projector(state.q, frame))
    plan.preflight(guard)
    return plan


def _arms_settled(state, target):
    """Only driven joints track a target. All joints must be nearly stationary."""
    error = np.abs(state.q[ARMS] - target)
    error[20 - 15] = 0  # The bridge monitors passive wrist drift from acquisition.
    return (
        error.max() <= limits.motion.arm_settle_rad
        and np.max(np.abs(state.dq[ARMS])) <= limits.posture.upper_body_speed_rad_s
    )


class Presets:
    """A single servo owns both arms from the first pose through an optional pickup handoff.

    Planning and operator decisions run on the station thread. The servo sends
    the last approved endpoint continuously only while the operator is present.
    Neither a motion button nor a heartbeat can clear a latched stop.
    """

    POSES = POSES
    check_inputs = staticmethod(check_inputs)

    def __init__(self):
        self.pending = queue.Queue(maxsize=1)
        self.thread = None
        self.first_beat = threading.Event()
        self.shutdown = threading.Event()
        self.takeover = threading.Event()
        self.lease = None
        self.until = 0
        self.failed = None

    def authorize(self, station, challenge):
        # The station lock serializes authorization and heartbeat renewal.
        if self.lease is None:
            self.lease = challenge
            self.until = time.monotonic() + limits.station.heartbeat_lease_s
        else:
            self._guard(station)
        station.info.update(pose_lease=self.lease, pose_holding=False, step=None, progress=0)

    def heartbeat(self, station, challenge):
        if not challenge or challenge != self.lease:
            raise RuntimeError("Invalid pose lease")
        if self.takeover.is_set():
            return
        self._guard(station)
        self.until = time.monotonic() + limits.station.heartbeat_lease_s
        self.first_beat.set()

    def _guard(self, station):
        if self.shutdown.is_set() or station.cancelled.is_set():
            raise RuntimeError("Posture control stopped.")
        if time.monotonic() >= self.until:
            raise RuntimeError("Posture heartbeat expired.")

    def run(self, station, path):
        """Preflight each single-use request without blocking any active hold."""
        destination, label = POSES[path]
        if not self.first_beat.wait(limits.station.heartbeat_lease_s):
            raise RuntimeError("Posture heartbeat not confirmed.")
        self._guard(station)
        state = station._check_pose_request(path)
        plan = preflight_pose(station, state, destination, lambda: self._guard(station))
        self._guard(station)
        unchanged(state, station._check_pose_request(path))
        if time.monotonic() >= station.expires:
            raise RuntimeError("Posture request expired during preflight.")
        station.event(
            "moving", f"Moving to {label}. Supervise both arms.", duration_s=plan.duration
        )
        self.pending.put_nowait((plan, station.expires))
        if self.thread is None:
            self.thread = threading.Thread(
                target=self._worker, args=(station,), name="arm-posture", daemon=True
            )
            self.thread.start()

    def _worker(self, station):
        bridge = station.bridge
        try:
            self._guard(station)
            bridge.begin_pose()
            self._servo(station)
        except BaseException as exc:
            self.failed = str(exc) or "Posture controller interrupted."
            if bridge.pose_active and not station.info["stop_pending"]:
                station.request_latch()
            station.cancelled.set()
            station.event("stopped", self.failed, pose_holding=False, pose_lease=None)
        finally:
            bridge.release_pose()

    def _servo(self, station):
        bridge = station.bridge
        plan = None
        moving = False
        last = time.monotonic()
        while True:
            now = time.monotonic()
            self._guard(station)
            frame = _frame(station.camera)
            state = bridge.read()
            if not moving and not self.pending.empty():
                plan, expiry = self.pending.get_nowait()
                if now >= expiry:
                    raise RuntimeError("Posture request expired before start.")
                unchanged(plan.start, state)
                moving = True
                index = 0
                start = leg_start = last = now
                elapsed = completed = 0.0
                # Recheck actual clearance with fresh depth after acquisition.
                plan.observe(state, frame, station.robot.projector(state.q, frame))
            if plan is None:
                raise RuntimeError("Missing authorized arm trajectory")
            plan.check(state.q, limits.workspace.measured_clearance_m)
            leg = plan.legs[index]
            if moving:
                if now - start >= limits.posture.preset_timeout_s:
                    raise RuntimeError("Posture transition timed out.")
                if now - leg_start > leg.duration + limits.motion.segment_timeout_margin_s:
                    raise RuntimeError("Arm waypoint did not settle in time.")
                elapsed = min(leg.duration, elapsed + min(now - last, limits.motion.max_step_s))
            last = now
            target = leg.target(elapsed)
            torque = plan.gravity(state, target)
            self._guard(station)
            bridge.send_pose(target, gravity=torque)
            if moving:
                station.update(step=leg.label, progress=(completed + elapsed) / plan.duration)
                if elapsed >= leg.duration and _arms_settled(state, target):
                    completed += leg.duration
                    if index + 1 < len(plan.legs):
                        index += 1
                        leg_start = now
                        elapsed = 0.0
                    else:
                        if right_pose(state) != plan.destination:
                            raise RuntimeError("Measured arm endpoint not reached.")
                        moving = False
                        station.event(
                            "reported",
                            f"Holding {plan.destination} pose. Keep the console open.",
                            pose_holding=True,
                            progress=1,
                            step=leg.label,
                        )
            if self.takeover.is_set():
                if moving or plan.destination != "initial":
                    raise RuntimeError("Invalid task handoff")
                return
            self.shutdown.wait(max(0, PERIOD - (time.monotonic() - now)))

    def handoff(self, station):
        """Transfer an initial-pose hold directly to the supervised task stream."""
        if self.thread is None:
            return
        self._guard(station)
        if not station.info["pose_holding"] or not station.bridge.writable:
            raise RuntimeError("No supervised initial hold to transfer.")
        self.takeover.set()
        self.thread.join(timeout=limits.bridge.command_silence_s)
        if self.thread.is_alive() or self.failed:
            raise RuntimeError(self.failed or "Posture handoff timed out.")
        station.update(pose_lease=None, pose_holding=False)

    def close(self, station):
        self.shutdown.set()
        if self.thread is not None:
            if station.bridge.pose_active and not station.info["stop_pending"]:
                station.request_latch()
            self.thread.join()
        with station.lock:
            station.info.update(pose_lease=None, pose_holding=False)
