"""Astra's motion port and uninterrupted bilateral feedback loop.

Only the servo thread sends targets. Planning runs on a detached model and
publishes one validated trajectory at a time. Between commands, including
model calls, the last requested finger closure and arm targets stay active.
"""

import queue
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

import bench_vision
import task_policy
from coffee_capabilities import INSTRUMENTED as BENCH
from motion_control import Replan, resolve_target
from primitives import Command
from real_motion import PERIOD, opposing_pads
from robot_limits import limits
from robot_signals import hand_bounds
from sequence_ik import SequenceIK
from task_machine import Blocked

# The service pad is a destination specified in the task, not a detected object.
SERVICE_M = (0.315, -0.335, 0.0)


def examples(task):
    """Geometric examples in the prompt only. No local execution fallback."""
    if task.number in (2, 8, 9):
        from right_skills import batches
    elif task.number == 3:
        from right_switch import batches
    elif task.number in (5, 6, 7):
        from right_kettle import batches
    elif task.number == 4:
        return [[Command("wait_until", "both", "boiled", (), BENCH.wait_seconds)]]
    else:
        from coffee_examples import examples as batches
    return batches(task.id)


def landmarks(selected):
    tasks = {t.number for t in selected}
    result = []
    if tasks & {2, 3, 6, 8}:
        result.append("grounds")
    if tasks & {3, 5, 7, 8}:
        result.append("switch")
    return result


class Sequence:
    """Session-local planning and verified execution from one live sensor stream."""

    def __init__(self, app, origins, allowed):
        self.app = app
        self.io = app.robot.bench_port
        self.origins = dict(origins, table=np.zeros(3), serve=np.asarray(SERVICE_M))
        if "switch" in origins:
            self.origins["kettle_base"] = origins["switch"] + bench_vision.SWITCH_TO_BASE_M
        self.available = BENCH if allowed is None else BENCH.restrict(allowed)
        self.pending = queue.SimpleQueue()
        self.paths = deque()
        state = app.plan.start if app.plan else app.bridge.read()
        table_z = app.plan.bench.table_z_m if app.plan else app.bench.table_z_m
        self.servo = SequenceIK(state, table_z)
        self.planner = SequenceIK(state, table_z)
        self.target = state.q.copy()
        self.target[22:29] = self.io.instruments()["left_rad"]
        if app.plan:
            self.target[29:43] = app.plan.segments[-1].at(1.0)
        # Encoder noise at a joint stop must not become an out-of-range target.
        self.target[15:] = np.clip(self.target[15:], self.planner.lo[15:], self.planner.hi[15:])
        self.planner.q[:] = self.target
        self.baseline = None
        self.stamp = None
        self.task = None
        self.handle_grip = False

    def serve(self, baseline, report):
        """Called once by the original motion thread, never from the web server."""
        self.baseline = baseline
        remaining = None
        while True:
            now = time.monotonic()
            self.app.guard()
            if remaining is None:
                try:
                    path, done = self.pending.get_nowait()
                except queue.Empty:
                    pass
                else:
                    remaining = iter(path)
                    index = 0
            if remaining is not None:
                sample = next(remaining, None)
                if sample is None:
                    remaining = None
                    done.set()
                else:
                    index += 1
                    self.target = sample
                    self.app.update(progress=index / len(path))
            self.tick(report)
            time.sleep(max(0, PERIOD - (time.monotonic() - now)))

    def tick(self, report):
        """Check current measurements before renewing the two arm and hand targets."""
        self.app.guard()
        state = self.app.bridge.read()
        instruments = self.io.instruments()
        q = state.q.copy()
        q[22:29] = instruments["left_rad"]
        self.servo.check(q)
        pads = opposing_pads(self.baseline, state.pressure)
        if not instruments["mug_supported"] and min(pads) < self.app.bench.contact_kpa:
            raise RuntimeError("Opposing contact lost with the unsupported mug.")
        if not instruments["seated"] and instruments["handle_force_n"] <= 0:
            raise RuntimeError("Lost the kettle handle before reaching the base.")
        tau = self.servo.gravity(state, self.target)
        self.app.guard()
        self.io.send_sequence(self.target, gravity=tau, handle=self.handle_grip)
        report(contact_kpa=pads, instruments=instruments)

    def measured_wrist(self, state, side):
        original = self.planner.q
        try:
            self.planner.q = state.q
            return self.wrist(side)
        finally:
            self.planner.q = original

    def origin(self, name):
        return self.origins[name]

    def wrist(self, side):
        return self.planner.wrist(side)

    def placement(self, frame, state, sensors):
        """Measure only at decision and verification boundaries, outside the servo."""
        camera = self.app.robot.projector(state.q, frame)
        result = bench_vision.placement(
            camera,
            frame.rgb,
            self.app.bench,
            self.origin("grounds"),
            self.app.landmarks["grounds"],
            supported=(
                sensors["filter_supported"] and sensors["mug_upright"] and sensors["scale_g"] > 0
            ),
        )
        self.app.update(placement=result)
        return result

    def observe(self):
        self.app.guard()
        frame = self.app.camera.latest()
        state = self.app.bridge.read()
        deadline = time.monotonic() + limits.station.new_image_timeout_s
        while self.stamp is not None and frame.timestamp <= self.stamp:
            if time.monotonic() >= deadline:
                raise Blocked("No fresh head image after the last decision.")
            self.app.guard()
            self.app.cancelled.wait(0.01)
            frame = self.app.camera.latest()
            state = self.app.bridge.read()
        self.stamp = frame.timestamp
        issues = self.app.robot.planning_issues(frame, True)
        if issues:
            raise Blocked(". ".join(issues))
        feedback = self.io.instruments()
        feedback["opposing_kpa"] = opposing_pads(self.baseline, state.pressure)
        feedback["grip_threshold_kpa"] = self.app.bench.contact_kpa
        feedback["right_hand_range_rad"] = [
            bound[36:43].tolist() for bound in (self.planner.lo, self.planner.hi)
        ]
        feedback["origins_mm"] = {k: (1000 * v).round(3).tolist() for k, v in self.origins.items()}
        if self.task.number == 2:
            feedback["placement"] = self.placement(frame, state, feedback)
        feedback["right_rad"] = state.q[29:43].tolist()
        feedback["left_arm_rad"] = state.q[15:22].tolist()
        feedback["imu_rpy_rad"] = state.rpy.tolist()
        feedback["target_wrists_mm_deg"] = {}
        feedback["measured_wrists_mm_deg"] = {}
        feedback["hand_targets_rad"] = {
            "right": self.target[36:43].tolist(),
            "left": self.target[22:29].tolist(),
        }
        for side in ("left", "right"):
            p, r = self.measured_wrist(state, side)
            feedback["measured_wrists_mm_deg"][side] = (
                np.r_[p * 1000, Rotation.from_matrix(r).as_euler("xyz", degrees=True)]
                .round(3)
                .tolist()
            )
            p, r = self.wrist(side)
            feedback["target_wrists_mm_deg"][side] = (
                np.r_[p * 1000, Rotation.from_matrix(r).as_euler("xyz", degrees=True)]
                .round(3)
                .tolist()
            )
        return frame.rgb, feedback

    def preflight(self, commands, cancelled):
        """Reject the whole proposed batch before sending any part of it."""
        self.paths.clear()
        start = self.target.copy()
        self.planner.q[:] = start
        try:
            for index, cmd in enumerate(commands, 1):
                if cancelled.is_set():
                    raise InterruptedError("Stopped during motion preflight.")
                if cmd.op in ("hold", "wait_until"):
                    continue
                target = resolve_target(self, cmd)
                path = self.planner.compile(cmd.side, seconds=cmd.seconds, **vars(target))
                self.paths.append((cmd, path))
        except ValueError as exc:
            self.paths.clear()
            raise Replan(f"Command {index}: {exc}") from exc
        finally:
            self.planner.q[:] = start

    def move(self, command, target):
        self.app.guard()
        cmd, path = self.paths.popleft()
        if cmd != command:
            raise Blocked("Primitive differs from the preflighted request.")
        s = self.io.instruments()
        if target.hand is not None:
            if not s["mug_supported"]:
                raise Blocked("Support the mug before changing finger targets.")
            if not s["seated"]:
                raise Blocked("Seat the kettle before changing finger targets.")
        if self.task.number == 5 and cmd.op == "shift" and cmd.args[2] > 0:
            if not s["handle_load"]:
                raise Blocked("Kettle lift needs opposing handle contact.")
        done = threading.Event()
        self.app.update(
            step=f"{self.task.title} · {cmd.side} {cmd.op}",
            progress=0,
            duration_s=round(len(path) * PERIOD, 1),
        )
        self.pending.put((path, done))
        while not done.wait(0.05):
            self.app.guard()
        self.app.guard()
        self.planner.q[:] = path[-1]

    def maintain(self, command):
        self.app.update(step=f"{self.task.title} · {command.op}", duration_s=None, progress=None)
        if command.op == "wait_until":
            self.app.event(
                "waiting", f"{self.task.title} · Waiting for the {command.frame} signal."
            )
        deadline = time.monotonic() + command.seconds
        while True:
            self.app.guard()
            remaining = deadline - time.monotonic()
            if command.op == "wait_until":
                s = self.io.instruments()
                if s[command.frame]:
                    return
                if command.frame == "boiled":
                    if not (s["heating"] and s["seated"]):
                        raise Blocked("Heating interrupted before automatic cutoff.")
                    self.app.update(step=f"Waiting for boil · {s['temperature_c']:.1f} °C")
                if remaining <= 0:
                    raise Blocked(f"Timeout waiting for {command.frame}.")
            if remaining <= 0:
                return
            self.app.cancelled.wait(min(remaining, 0.1))

    def condition(self, number, state=None):
        s = self.io.instruments()
        if state is None:
            state = self.app.bridge.read()
        pads = opposing_pads(self.baseline, state.pressure)
        grip = min(pads) >= self.app.bench.contact_kpa
        released = max(pads) < self.app.bench.contact_kpa
        lifted = not s["mug_supported"] and grip and s["mug_upright"]
        filtered = s["filter_supported"] and s["mug_upright"] and s["scale_g"] > 0
        seated = s["seated"] and s["kettle_upright"]
        carried = not s["seated"] and s["handle_load"] and s["kettle_upright"]
        hot = s["boiled"] and not s["heating"] and s["temperature_c"] > 90
        coffee = s["received_ml"] > 10 and s["flow_ml_s"] == 0 and not s["spilled_ml"]

        def clear(side, frame, clearance):
            # The wrist can remain around the object after releasing pressure.
            # Compare encoder FK to the observed support, never a scene pose.
            if frame not in self.origins:
                return False
            p, _ = self.measured_wrist(state, side)
            return bool(np.linalg.norm(p - self.origins[frame]) > clearance)

        if number == 1:
            return lifted and not s["received_ml"]
        if number == 2:
            if not (
                filtered and released and not s["received_ml"] and clear("right", "grounds", 0.16)
            ):
                return False
            frame = self.app.camera.latest()
            if self.app.robot.planning_issues(frame, True):
                return False
            return self.placement(frame, state, s)["centered"]
        if number == 3:
            return filtered and seated and (s["heating"] or hot) and s["switch_mm"] < 0.8
        if number == 4:
            return filtered and seated and hot
        if number == 5:
            return carried and filtered and hot and not s["received_ml"]
        if number == 6:
            return carried and filtered and coffee
        if number == 7:
            # Complete the release before switching back to the mug range.
            # A narrowed range must never invalidate an active hold.
            lower, upper = hand_bounds()
            fingers = self.target[36:43]
            return (
                seated
                and not s["handle_force_n"]
                and np.all((lower <= fingers) & (fingers <= upper))
                and filtered
                and coffee
                and s["drained"]
                and clear("right", "kettle_base", 0.27)
            )
        if number == 8:
            return lifted and seated and coffee and s["drained"]
        if number == 9:
            return (
                s["service_supported"]
                and s["mug_upright"]
                and released
                and seated
                and coffee
                and clear("right", "serve", 0.16)
            )
        raise ValueError("Unknown goal condition")

    def verified(self):
        return self.condition(self.task.number)

    def begin(self, task):
        self.task = task
        if not self.condition(task.number - 1):
            raise Blocked(f"Task {task.number} requires measured evidence. {task.requirement}")
        self.app.update(placement=None)
        self.handle_grip = task.number in (5, 6, 7)
        self.planner.set_handle_grip(self.handle_grip)
        caps = replace(self.available, frames=tuple(self.origins))
        if task.number == 4:
            caps = caps.restrict([op for op in caps.ops if op in ("hold", "wait_until")])
        self.capabilities = caps

    def run(self):
        task = self.task

        def notify(event):
            action = event["action"]
            phase = {"thinking": "deciding", "act": "moving"}.get(action, "verifying")
            self.app.event(
                phase,
                f"{task.title} · {event['evidence']}",
                step=task.title,
                duration_s=None,
                progress=None,
            )

        task_policy.run_goal(
            task,
            self,
            self.app.directory / task.id,
            self.app.cancelled,
            policy="astra",
            demonstrations=examples(task),
            notify=notify,
        )
