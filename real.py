"""Shared operator controls, RGB-D observations and supervised motion for task 1."""

import base64
import json
import queue
import secrets
import threading
import time
from dataclasses import replace

import cv2
import numpy as np

import head_vision
import real_policy
from approach_check import ApproachCheck
from gpt_cli import dump
from mug_depth import depth_rim, estimate_table, level_rim
from pickup_review import PickupReview
from real_motion import (
    MotionTrace,
    MugPlan,
    check_pose,
    maintain_target,
    opposing_pads,
    pickup_start_readings,
    right_pose,
    run_trial,
    start_pose_issues,
    unchanged,
)
from rim_fit import AmbiguousRim, WeakRimEdges, refine
from robot_limits import limits
from robot_signals import contact_kpa


def project_mug(frame, uv, setup, camera, *, shadow=False, depth=None, diagnostics=None):
    z = setup.table_z_m + setup.mug_height_m
    seed = camera.unproject(uv, z)
    xy, support = refine(
        frame.rgb, seed, setup.mug_diameter_m / 2, lambda points: camera.project(points, z),
        shadow=shadow, rgbd=depth is not None and frame.sensor == "D435i", diagnostics=diagnostics,
    )
    if not shadow and frame.sensor == "D435i":
        if depth is None:
            raise ValueError("Pickup requires a successful depth fit")
        gap_mm = float(np.linalg.norm(xy - depth["xyz_m"][:2])) * 1000
        if not np.isfinite(gap_mm) or gap_mm > limits.station.rgb_depth_delta_mm:
            raise ValueError(f"RGB and depth centers disagree by {gap_mm:.1f} mm. No motion.")
    return xy, camera.project(xy, z), support


def check_height(target, measured_mm):
    offset = target.get("table_offset_mm")
    low, high = limits.station.measured_height_mm
    tolerance = limits.station.height_agreement_mm
    if (type(measured_mm) not in (float, int) or not low <= measured_mm <= high
            or offset is None or not np.isfinite(offset) or abs(offset - measured_mm) > tolerance):
        raise RuntimeError(f"Independent tabletop minus pelvis height must agree within {tolerance:g} mm.")


class Station:
    """One owner thread controls the bridge. The web server can only enqueue intents."""

    def __init__(self, robot, args, directory):
        # Select both streams together. No addresses or simulated scene
        # coordinates are retained in the controller's configuration.
        if robot is None or robot.backend != args.backend:
            raise ValueError("Robot I/O does not match the selected session")
        self.robot = robot
        self.camera = robot.camera
        self.bridge = robot.body
        self.presets = robot.presets
        self.pose_paths = self.presets.POSES if self.presets else ()
        self.bench = args.bench
        self.guide_enabled = args.guide
        self.review_enabled = args.review
        self.directory = directory
        self.lock = threading.RLock()
        self.jobs = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.heartbeat_received = threading.Event()
        self.execute = args.execute
        self.level_table = not self.execute or args.level_table
        self.poses_enabled = self.presets is not None and (args.enable_poses or self.execute)
        self.pose_challenge = None
        self.pose_until = 0.0
        self.plan = None
        self.review = None
        self.approach = None
        self.plan_sensor = None
        self.reference_frame = None
        self.last_depth = None
        self.reference_final = False
        self.expires = self.lease_until = 0.0
        self.attempt = 0
        self.finished = False
        # The motion thread owns the command stream from pickup through
        # the entire hold. Only the supervisor writes files and waits for Astra.
        self.servo = None
        self.sequence = None
        self.servo_fault = None
        self.hold_ready = threading.Event()
        self.lift_completed = False
        self.baseline = None
        self.info = dict(
            stop_pending=False, holding=False,
            pose_lease=None, pose_holding=False,
            mode="pose_plan" if args.enable_poses else "execute" if self.execute else "shadow",
            robot=robot.label,
            backend=robot.backend,
            task_controls=True,
            review_enabled=args.review,
            guide_enabled=args.guide,
            observation_count=0,
            control_limits=dict(
                **vars(limits.console),
                max_observations=limits.vision.max_observations,
                measured_height_mm=limits.station.measured_height_mm,
                height_agreement_mm=limits.station.height_agreement_mm,
            ),
            level_table=self.level_table,
            poses_enabled=self.poses_enabled,
            events=[],
            challenge=None,
            progress=0,
        )
        self.event(
            "idle",
            "The console enables each action when the robot is ready.",
        )

    def event(self, phase, message, **values):
        with self.lock:
            if self.cancelled.is_set() and phase != "stopped":
                return
            if (self.execute or self.poses_enabled) and phase in ("finished", "reported"):
                try:
                    self.reference_frame = self.camera.latest()
                    self.reference_final = True
                except RuntimeError:
                    self.reference_frame = None
            entry = dict(time=time.strftime("%H:%M:%S"), phase=phase, message=message)
            self.phase_started = time.monotonic()
            self.info.update(phase=phase, message=message, **values)
            self.info["events"] = [*self.info["events"][-19:], entry]
        print(entry["time"], message, flush=True)
        with (self.directory / "events.jsonl").open("a") as out:
            print(json.dumps(entry), file=out)

    def update(self, **values):
        with self.lock:
            if not self.cancelled.is_set():
                self.info.update(values)

    def snapshot(self):
        camera = self.camera.status()
        try:
            s = self.bridge.telemetry()
            bridge = dict(
                ok=True,
                ready=s.ready,
                mode=s.mode,
                panic=s.panic,
                gpio_ok=s.gpio_ok,
                reason=s.reason,
                temperature=s.temperature,
                thermal_block=s.thermal_block,
            )
            bridge["right_pose"] = right_pose(s)
            bridge["pickup_start"] = pickup_start_readings(s)
            bridge["start_issues"] = start_pose_issues(s, initial_pose=True, check_support=self.execute)
            bridge["base_tilt"] = dict(peak=float(np.max(np.abs(s.rpy[:2]))),
                                       limit=limits.posture.base_tilt_rad)
            if self.baseline is not None:
                bridge["contact_kpa"] = opposing_pads(self.baseline, s.pressure)
            if s.thermal is not None:
                bridge["motor_temperatures_c"] = s.thermal.pairs.tolist()
                casing, winding = s.thermal.pairs.max(axis=0)
                bridge["casing"] = dict(
                    peak=float(casing), limit=limits.thermal.casing_limit_c,
                    warning=limits.thermal.casing_warning_c,
                )
                bridge["winding"] = dict(peak=float(winding), limit=limits.thermal.winding_limit_c)
        except RuntimeError as exc:
            bridge = dict(
                ok=False, ready=False, mode=None, panic=None, reason=str(exc), temperature=None
            )
        issues, notes = [], []
        if self.info["task_controls"] and camera["ok"]:
            try:
                frame = self.camera.latest()
                issues = self.robot.planning_issues(frame, bridge["ok"], notes=notes)
            except RuntimeError:
                camera = self.camera.status()
        with self.lock:
            pose_block = ""
            pickup_blocks = []
            if self.info["task_controls"]:
                if self.execute:
                    pickup_blocks.extend(issues)
                    if self.info["phase"] not in ("moving", "latching", "finished"):
                        pickup_blocks.extend(bridge.get("start_issues", []))
                    if not self.bridge.stop_connected:
                        pickup_blocks.append("Waiting for the stop channel.")
                if bridge["panic"]:
                    pickup_blocks.append("Bridge stop latched. The console does not rearm it.")
                elif not bridge["ready"]:
                    pickup_blocks.append("Bridge interlock active or unavailable.")
                if self.execute and camera.get("sensor") != "D435i":
                    pickup_blocks.append("Waiting for the D435i head stream.")
                if self.bench is None or self.bench.contact_kpa is None:
                    pickup_blocks.append("Dex3 lift threshold unvalidated.")
                if not self.execute:
                    pickup_blocks.insert(0, "Pickup execution is disabled in this session, even after a successful plan.")
                if not self.poses_enabled:
                    pose_block = "Pose controls unavailable in this session."
                elif (self.info["phase"] in ("idle", "reported", "preview", "ready")
                      and not self.finished and not self.cancelled.is_set()):
                    try:
                        self._check_pose_request()
                    except (RuntimeError, ValueError) as exc:
                        pose_block = str(exc)
                    else:
                        if self.pose_challenge is None or time.monotonic() >= self.pose_until:
                            self.pose_challenge = secrets.token_urlsafe(32)
                            self.pose_until = time.monotonic() + limits.station.plan_ttl_s
                else:
                    pose_block = "Finish the current operation first."
                if pose_block:
                    self.pose_challenge = None
            data = dict(self.info, camera=camera, bridge=bridge, planning_issues=issues, pickup_notes=notes,
                        pose_block=pose_block, pose_challenge=self.pose_challenge, pickup_blocks=pickup_blocks)
            if self.reference_frame is not None:
                data["reference"] = dict(timestamp=self.reference_frame.timestamp,
                                         final=self.reference_final)
            if data["phase"] in ("deciding", "locating", "inspecting", "reviewing"):
                data["decision_s"] = time.monotonic() - self.phase_started
            return data

    def _check_pose_request(self, path=None):
        if not self.poses_enabled or self.finished or self.cancelled.is_set():
            raise RuntimeError("No authorized pose controls")
        if self.bench is None:
            raise RuntimeError("Posture control requires a measured bench profile.")
        state = self.presets.check_inputs(self.camera, self.bridge)
        origin = right_pose(state)
        if not (origin in ("rest", "initial") and
                (path is None or path == ("/api/initial-pose" if origin == "rest" else "/api/rest-pose"))):
            raise RuntimeError("Unexpected measured start for this pose request.")
        return state

    def _invalidate_pickup(self):
        self.pose_challenge = None
        self.reference_frame = None
        self.plan = self.plan_sensor = self.review = self.approach = None
        self.info.update(challenge=None, observation_count=0, astra_review=None, guide_status=None,
                         target=None, duration_s=None, objects=[], skills=None, primitives=None,
                         depth_check=None, step=None, progress=0, close_heights=None,
                         close_target_mm=None, planned_heights=None)

    def _check_pickup_plan(self):
        # The preflighted primitives must match the planner's proposal when
        # the controller takes ownership of the command stream.
        if (not self.execute or self.plan is None or self.plan.shadow or not self.plan.primitives
                or self.info.get("primitives") != [c.as_dict() for c in self.plan.primitives]):
            raise RuntimeError("No approved GPT pickup plan")

    def request_latch(self):
        """Signal the independent stop path, including during preset dispatch."""
        with self.lock:
            self.info["stop_pending"] = True
            self.bridge.request_stop()

    def confirm_latch(self):
        """Only the owner waits. The operator can still request an emergency stop."""
        with self.lock:
            self.info["stop_pending"] = True
        confirmed = self.bridge.stop()
        if confirmed:
            with self.lock:
                self.info["stop_pending"] = False
        return confirmed

    def command(self, path, challenge=None, *, measured_mm=None):
        now = time.monotonic()
        with self.lock:
            phase = self.info["phase"]
            if path == "/api/stop" and (self.execute or self.poses_enabled or self.info["stop_pending"]):
                self.pose_challenge = None
                self.cancelled.set()
                self.lease_until = 0
                self.finished = True
                self.info.update(challenge=None, holding=False, phase="stopped",
                                 message="Stop requested. Verify the bridge latch and the robot.")
                self.request_latch()
                return
            if path == "/api/heartbeat" and self.finished and self.info["challenge"] is None:
                # A last browser heartbeat may arrive while the bridge confirms
                # its stop. It must neither renew control nor obscure the result.
                return
            if path == "/api/heartbeat":
                if (not self.execute or self.cancelled.is_set() or not challenge
                        or challenge != self.info["challenge"] or now >= self.lease_until
                        or (phase != "moving" and not self.info["holding"] and not self.info.get("running"))):
                    raise RuntimeError("Control lease expired or invalid action")
                self.lease_until = now + limits.station.heartbeat_lease_s
                self.heartbeat_received.set()
                return
            if path == "/api/pose-heartbeat" and self.presets:
                self.presets.heartbeat(self, challenge)
                return
            if self.finished:
                raise RuntimeError("The approved pickup has already been consumed.")
            if path in self.pose_paths:
                if (phase not in ("idle", "reported", "preview", "ready") or not challenge
                        or challenge != self.pose_challenge or now >= self.pose_until):
                    raise RuntimeError("Pose command unavailable or expired")
                self._check_pose_request(path)
                self.presets.authorize(self, challenge)
                self._invalidate_pickup()
                self.info.update(phase="checking", message="Checking depth and arm clearance…")
                self.expires = min(self.pose_until, now + limits.station.preset_dispatch_s)
                self.jobs.put(path)
                return
            if path not in ("/api/locate", "/api/plan-pickup", "/api/start", "/api/heartbeat"):
                raise RuntimeError("Unknown task control.")
            if phase in ("checking", "unconfirmed", "rejected", "stopped", "finished", "error"):
                raise RuntimeError("Inspect the robot and the panel before continuing.")
            if path in ("/api/locate", "/api/plan-pickup"):
                if self.finished or phase in ("locating", "inspecting", "planning", "deciding", "moving"):
                    raise RuntimeError("Cannot localize during this trial")
                frame = self.camera.latest()
                plan_pickup = path == "/api/plan-pickup"
                if plan_pickup:
                    check_pose(self.bridge.read(), initial_pose=True, check_support=self.execute)
                if self.execute:
                    issues = self.robot.planning_issues(frame, True)
                    if issues:
                        raise RuntimeError(". ".join(issues))
                self._invalidate_pickup()
                self.reference_frame = None
                self.phase_started = now
                self.info.update(
                    phase="locating",
                    message="Preparing the camera frame…",
                    target=None, objects=[], challenge=None, duration_s=None,
                )
                self.jobs.put("plan-pickup" if plan_pickup else "locate")
                return
            if (
                not self.execute
                or not challenge
                or challenge != self.info.get("challenge")
                or self.cancelled.is_set()
            ):
                raise RuntimeError("Motion disabled or plan expired")
            if path == "/api/start" and phase == "ready" and now < self.expires:
                if self.level_table:
                    check_height(self.info["target"], measured_mm)
                    self.measured_mm = measured_mm
                self._check_pickup_plan()
                self.heartbeat_received.clear()
                self.lease_until = now + limits.station.heartbeat_lease_s
                self.info["phase"] = "moving"
                self.jobs.put("move")
            else:
                raise RuntimeError("Control lease expired or invalid action")

    def plan_pickup(self):
        """The model can request another observation only while the body is idle."""
        for count in range(1, limits.vision.max_observations + 1):
            if self.cancelled.is_set():
                raise RuntimeError("Planning cancelled")
            self.update(observation_count=count)
            try:
                return self.locate(plan_pickup=True)
            except real_policy.Reobserve:
                previous = self.reference_frame
                self.event("locating", "Astra requested a new observation.", target=None,
                           depth_check=None)
                deadline = time.monotonic() + limits.station.new_image_timeout_s
                while self.camera.latest().timestamp <= previous.timestamp:
                    if self.cancelled.wait(0.01) or time.monotonic() >= deadline:
                        raise RuntimeError("No new head image. Planning cancelled.")
        raise RuntimeError("Observation limit reached. No plan.")

    def locate(self, *, plan_pickup=False):
        self.plan = None
        self.attempt += 1
        folder = self.directory / f"capture-{self.attempt:02d}"
        folder.mkdir()
        observed = self.robot.observe()
        frame, start = observed.frame, observed.state
        with self.lock:
            self.reference_frame = frame
            self.reference_final = False
        issues = self.robot.planning_issues(frame, start is not None)
        # Preserve the measured pose even if the rim or depth fit fails.
        observation = dict(action="plan-pickup" if plan_pickup else "locate",
                           timestamp=frame.timestamp, sensor=frame.sensor,
                           planning_issues=issues)
        if self.bench is not None:
            observation["bench"] = dict(table_z_m=self.bench.table_z_m,
                                        mug_height_m=self.bench.mug_height_m,
                                        mug_diameter_m=self.bench.mug_diameter_m)
        if start is not None:
            observation.update(waist_rad=start.q[12:15].tolist(),
                               imu_rpy_rad=start.rpy.tolist(),
                               base_tilt_limit_rad=limits.posture.base_tilt_rad,
                               right_pose=right_pose(start),
                               pickup_start=pickup_start_readings(start),
                               start_issues=start_pose_issues(start, initial_pose=True, check_support=self.execute),
                               stop_latched=start.panic)
        dump(folder / "observation.json", observation)
        if (self.execute or plan_pickup) and issues:
            raise RuntimeError(". ".join(issues))
        if plan_pickup:
            check_pose(start, initial_pose=True, check_support=self.execute)
            if self.execute and not start.ready:
                raise RuntimeError("Bridge interlock active. No pickup request.")
        action = "Pick up the mug" if plan_pickup else "Locate mug"
        self.event("locating", f"{action} · Locating the mug rim with GPT-6.3…")
        uv, score = head_vision.locate_gpt(frame.rgb, "mug", out=folder, cancelled=self.cancelled)
        if self.cancelled.is_set():
            raise RuntimeError("Localization cancelled")
        target = dict(uv=uv.tolist(), confidence=score)
        self.update(target=target)
        if issues:
            self.event("preview", "Image coordinates only. " + ". ".join(issues) + ". No motion.")
            return
        self.event("planning", "Estimating the mug rim in pelvis coordinates…")
        setup = self.bench
        cam = self.robot.projector(start.q, frame)
        depth = None
        if frame.sensor == "D435i":
            diagnostic = dict(limit_mm=limits.station.rgb_depth_delta_mm)
            if self.level_table:
                diagnostic["configured_mm"] = 1000 * setup.table_z_m
                try:
                    surface = estimate_table(frame, cam, uv, setup.mug_height_m, start.rpy)
                    _, surface["level_z_m"] = level_rim(surface, cam, uv, setup.mug_height_m)
                    diagnostic["surface"] = surface
                    setup = replace(setup, table_z_m=surface["z_m"])
                    if not replace(setup, table_z_m=surface["level_z_m"]).supports_geometry(shadow=True):
                        raise ValueError("Estimated table outside the modeled height range")
                except ValueError as exc:
                    diagnostic["error"] = f"Table estimate unavailable for planning. {exc}"
                    self.update(depth_check=diagnostic)
                    dump(folder / "depth-check.json", diagnostic)
                    self.event("preview", diagnostic["error"] + ". Pixels only.")
                    return
            try:
                depth = depth_rim(frame, cam, setup, uv, diagnostics=diagnostic, rpy=start.rpy)
            except ValueError as exc:
                diagnostic["error"] = str(exc)
            else:
                diagnostic.update(depth)
                target = dict(target, depth_xy_m=depth["xyz_m"][:2])
            self.update(depth_check=diagnostic)
            dump(folder / "depth-check.json", diagnostic)
            if not self.execute and "surface_sectors" in diagnostic:
                # Preserve the same raw image for offline diagnosis, even on a rejected fit.
                (folder / "head-depth.png").write_bytes(base64.b64decode(frame.depth_png, validate=True))
            if self.execute:
                if depth is None:
                    raise ValueError("No pickup plan. " + diagnostic["error"])
                self.last_depth = frame.depth_png
        fit = {}
        try:
            xy, center, support = project_mug(frame, uv, setup, cam, shadow=not self.execute,
                                              depth=depth, diagnostics=fit)
        except (WeakRimEdges, AmbiguousRim) as exc:
            if self.execute:
                raise
            outcome = "Depth estimate only. No path." if depth else "No 3D position or path."
            self.event("preview", f"Mug located in pixels. {exc}. {outcome}")
            return
        xyz = [*xy.tolist(), setup.table_z_m + setup.mug_height_m]
        if self.level_table and frame.sensor == "D435i":
            # Fit in the native camera geometry first. Transform both observations
            # together, preserving the original pixel and all edge rejection criteria.
            target["raw_xyz_m"] = xyz
            target["table_offset_mm"] = 1000 * (np.dot(surface["up"], cam.position) + surface["distance_m"])
            rim, local_z = level_rim(surface, cam, center, setup.mug_height_m)
            xy, xyz = rim[:2], rim.tolist()
            setup = replace(setup, table_z_m=local_z)
            diagnostic["surface"] = dict(surface, level_z_m=local_z)
            self.update(depth_check=diagnostic)
            if depth:
                wall_uv = cam.project(depth["xyz_m"][:2], depth["xyz_m"][2])
                wall, _ = level_rim(surface, cam, wall_uv, setup.mug_height_m)
                target["depth_xy_m"] = wall[:2].tolist()
            dump(folder / "depth-check.json", diagnostic)
        target = dict(target, xy_m=xy.tolist(), uv=center.tolist(), support=support, rim_fit=fit,
                      table_z_m=setup.table_z_m, xyz_m=xyz)
        if getattr(cam, "nominal_mount", False):
            target["nominal_mount"] = True
        self.update(target=target)
        dump(folder / "estimate.json", target)
        if depth:
            gap_mm = float(np.linalg.norm(xy - target["depth_xy_m"])) * 1000
            comparison = dict(diagnostic, delta_mm=gap_mm)
            self.update(depth_check=comparison)
            dump(folder / "depth-check.json", comparison)
            if gap_mm > limits.station.rgb_depth_delta_mm:
                self.event("preview", f"Depth and RGB centers differ by {gap_mm:.1f} mm "
                           f"(limit {limits.station.rgb_depth_delta_mm:g} mm). Check calibration. No path.")
                return
        if not plan_pickup:
            self.event("preview", "Rim estimated. Preparing a pickup captures a fresh image at the initial pose.")
            return
        if self.execute and depth is None:
            raise RuntimeError("Aligned depth is required for execution.")
        if setup.contact_kpa is None and (self.execute or setup.shadow_contact_kpa is None):
            self.event("preview", "Rim coordinates only. Validate the Dex3 contact threshold before planning.")
            return
        self.update(message="Checking the current pose and arm path…")
        current = self.bridge.read()
        unchanged(start, current)
        check_pose(current, initial_pose=True, check_support=self.execute)
        if getattr(cam, "nominal_mount", False):
            raise ValueError("Pickup needs the measured camera mount.")
        self._repeat_observation(start, frame, target)
        self.event("deciding", "GPT-6.3 is reviewing the observed mug and measured joints…")
        requested = real_policy.request_pickup(
            folder, start, target, diameter_m=setup.mug_diameter_m, cancelled=self.cancelled,
            observation=self.info["observation_count"] or 1,
        )
        if self.cancelled.is_set() or not requested:
            raise RuntimeError("No valid stage 1 request")
        self.event("planning", "Checking Astra's pickup primitives and conditional lift…",
                   skills=[c.op for c in requested], primitives=[c.as_dict() for c in requested])
        current = self._repeat_observation(start, frame, target)
        if self.level_table and frame.sensor == "D435i":
            self.plan = MugPlan(current, xy, self.bench, shadow=not self.execute,
                                primitives=requested, cancelled=self.cancelled,
                                table_offset_mm=target["table_offset_mm"])
        else:
            self.plan = MugPlan(current, xy, setup, shadow=not self.execute,
                                primitives=requested, cancelled=self.cancelled)
        self.plan_sensor = frame.sensor
        self.recheck()
        dump(
            folder / "plan.json",
            dict(
                shadow=self.plan.shadow,
                close_target_mm=self.plan.close_height_mm,
                planned_heights=self.plan.planned_heights,
                primitives=[c.as_dict() for c in self.plan.primitives] if self.plan.primitives else None,
                camera_timestamp=frame.timestamp,
                target_joints="right arm and right Dex3",
                contact_kpa=setup.contact_kpa,
                shadow_contact_kpa=setup.shadow_contact_kpa,
                start_q=current.q.tolist(),
                segments=[
                    dict(
                        label=s.label,
                        duration=s.duration,
                        times=s.times.tolist()
                        if s.times is not None
                        else np.linspace(0, s.duration, len(s.samples)).tolist(),
                        targets=s.samples.tolist(),
                    )
                    for s in self.plan.segments
                ],
            ),
        )
        self.update(duration_s=round(self.plan.duration, 1), close_target_mm=self.plan.close_height_mm,
                    planned_heights=self.plan.planned_heights)
        if not self.execute:
            self.event("preview", "Right-hand path checked from measured pose. No commands sent.")
            return
        if not self.bridge.read().ready:
            raise RuntimeError(
                "Bridge interlock active. Check the operator panel and locate again."
            )
        contact_kpa(current.pressure, current.pressure)
        if self.cancelled.is_set():
            raise RuntimeError("Planning cancelled")
        if self.guide_enabled:
            self.approach = ApproachCheck(folder, target)
        if self.review_enabled:
            self.review = PickupReview(folder, frame, start)
        self.expires = time.monotonic() + limits.station.plan_ttl_s
        self.event(
            "ready",
            "The 55 mm lift is ready. The robot will keep holding the mug after the lift.",
            challenge=self.info["challenge"] if self.info.get("running") else secrets.token_urlsafe(24),
        )

    def _repeat_observation(self, start, captured, target):
        """A model decision may take seconds. Reacquire both observations before use."""
        current = self.bridge.read()
        unchanged(start, current)
        check_pose(current, initial_pose=True, check_support=self.execute)
        if self.cancelled.is_set() or (self.execute and not current.ready):
            raise RuntimeError("Pickup cancelled or bridge interlock active")
        frame = self.camera.latest()
        if self.execute:
            # The publisher can reuse a raw depth image under a new RGB stamp.
            deadline = time.monotonic() + limits.station.new_depth_timeout_s
            while not frame.depth_png or frame.depth_png == self.last_depth:
                if time.monotonic() >= deadline or self.cancelled.wait(0.01):
                    raise RuntimeError("No updated D435i depth image. No motion.")
                frame = self.camera.latest()
            if frame.depth_png == captured.depth_png:
                raise RuntimeError("Original depth image repeated. No motion.")
        if frame.sensor != captured.sensor:
            raise RuntimeError("Head camera changed. Locate the mug again.")
        if frame.timestamp <= captured.timestamp:
            raise RuntimeError("Waiting for a new camera frame. Locate again.")
        camera = self.robot.projector(current.q, frame)
        depth = None
        setup = self.bench
        checks = limits.station
        if self.level_table and frame.sensor == "D435i":
            surface = estimate_table(frame, camera, target["uv"], setup.mug_height_m, current.rpy)
            setup = replace(setup, table_z_m=surface["z_m"])
            if self.execute or "depth_xy_m" in target:
                depth = depth_rim(frame, camera, setup, target["uv"])
                self.last_depth = frame.depth_png
            offset = 1000 * (np.dot(surface["up"], camera.position) + surface["distance_m"])
            if abs(offset - target["table_offset_mm"]) > checks.offset_drift_mm:
                raise RuntimeError("Table offset changed. Locate again.")
            if self.execute and self.finished:
                check_height(dict(table_offset_mm=offset), self.measured_mm)
        elif self.execute:
            depth = depth_rim(frame, camera, self.bench, target["uv"])
            if np.linalg.norm(np.asarray(depth["xyz_m"][:2]) - target["depth_xy_m"]) > checks.depth_drift_mm / 1000:
                raise RuntimeError(f"Depth center changed by over {checks.depth_drift_mm:g} mm. No motion.")
            self.last_depth = frame.depth_png
        xy, center, _ = project_mug(frame, target["uv"], setup, camera,
                               shadow=not self.execute, depth=depth)
        if self.level_table and frame.sensor == "D435i":
            rim, local_z = level_rim(surface, camera, center, setup.mug_height_m)
            if abs(local_z - target["table_z_m"]) > checks.height_drift_mm / 1000:
                raise RuntimeError(f"Table height changed by over {checks.height_drift_mm:g} mm. Locate again.")
            xy = rim[:2]
            if depth:
                wall_uv = camera.project(depth["xyz_m"][:2], depth["xyz_m"][2])
                wall, _ = level_rim(surface, camera, wall_uv, setup.mug_height_m)
                if (np.linalg.norm(wall[:2] - target["depth_xy_m"]) > checks.depth_drift_mm / 1000 or
                        np.linalg.norm(wall[:2] - xy) * 1000 > checks.rgb_depth_delta_mm):
                    raise RuntimeError("Depth center inconsistent. Locate again.")
        if np.linalg.norm(xy - target["xy_m"]) > checks.rim_drift_mm / 1000:
            raise RuntimeError("Mug moved or rim estimate changed. Locate again.")
        return current

    def recheck(self):
        if self.reference_frame is None or self.reference_frame.sensor != self.plan_sensor:
            raise RuntimeError("No matching pickup capture")
        self._repeat_observation(self.plan.start, self.reference_frame, self.info["target"])

    def guard(self):
        if self.cancelled.is_set() or time.monotonic() >= self.lease_until:
            raise RuntimeError("Stop requested or dashboard heartbeat lost")
        self.camera.latest()

    def _drive(self, trace):
        """One sender for the finite trajectory and its continuing endpoint."""

        def capture(phase, state, pads):
            self.review.sample(phase, self.camera.latest(), state, pads)

        def guide(state, *, request, closing):
            if request:
                self.approach.submit(self.camera.latest(), state)
            self.approach.check(closing=closing)
            self.update(guide_status=self.approach.status)

        def report_hold(**feedback):
            self.update(**feedback)
            if not self.hold_ready.is_set():
                # Publish success only after the first continued command.
                self.hold_ready.set()

        try:
            self.guard()
            if self.presets:
                self.presets.handoff(self)
            self.baseline = run_trial(
                self.plan, self.bridge, self.guard, self.update, trace=trace,
                capture=capture if self.review else None,
                guide=guide if self.approach else None,
            )
            # No logging, inference or operator wait may interrupt these sends.
            if self.sequence is None:
                maintain_target(self.plan, self.bridge, self.guard, report_hold, self.baseline)
            else:
                self.sequence.serve(self.baseline, report_hold)
            raise RuntimeError("Unexpected end of the target stream.")
        except BaseException as exc:
            with self.lock:
                if not self.cancelled.is_set():
                    self.servo_fault = str(exc) or "Motion controller interrupted."
                self.cancelled.set()
                self.info.update(holding=False, challenge=None)
                self.hold_ready.set()  # also wake a supervisor waiting for the lift
                controlling = self.bridge.armed or getattr(self.bridge, "pose_active", False)
                if controlling and not self.info["stop_pending"]:
                    self.request_latch()

    def close_motion(self):
        """End the single-use stream on operator stop, shutdown or failure only."""
        if self.servo is None:
            return
        with self.lock:
            self.cancelled.set()
            self.lease_until = 0
            self.info.update(holding=False, challenge=None)
            if self.bridge.armed and not self.info["stop_pending"]:
                self.request_latch()
        if self.servo.ident is not None:
            self.servo.join()
        self.servo = None

    def _save_motion(self, trace):
        try:
            trace.save(self.directory / "motion.npz")
            if self.plan is not None and self.plan.height_samples:
                dump(self.directory / "hand-heights.json",
                     dict(reference="mm above configured table, encoder FK",
                          close_target_mm=self.plan.close_height_mm,
                          samples=self.plan.height_samples))
        except OSError as exc:
            print(f"Could not save motion telemetry: {exc}", flush=True)

    def move(self):
        """Spend the plan once. A successful lift retains the same supervised lease."""
        trace = MotionTrace()
        self.finished = True
        try:
            self.guard()
            self._check_pickup_plan()
            if not self.heartbeat_received.wait(limits.station.heartbeat_lease_s):
                raise RuntimeError("Dashboard heartbeat not confirmed. No motion started.")
            self.guard()
            self.recheck()
            self.event("moving", "Supervise the pickup and hold. Use Stop or Escape to stop.")
            if self.approach:
                self.approach.start()
            self.servo = threading.Thread(
                target=self._drive, args=(trace,), name="task-servo", daemon=True
            )
            self.servo.start()
            self.hold_ready.wait()
            if self.servo_fault or self.cancelled.is_set():
                raise RuntimeError(self.servo_fault or "Motion stopped.")
            self.guard()
            self.lift_completed = True
            self.event(
                "holding", "Holding the mug raised. Keep this tab open and supervise the robot.",
                holding=True, lift_completed=True, progress=1, step="Holding final target",
                task_controls=False, poses_enabled=False,
            )
        except BaseException:
            self.close_motion()
            raise
        finally:
            if self.approach:
                self.approach.cancel()
            self._save_motion(trace)
        if self.review and not self.cancelled.is_set():
            self.event("reviewing", "Holding the mug while Astra reviews the pickup…")
            try:
                frame = self.review.final_frame(self.camera, self.cancelled)
                state = self.bridge.telemetry()
                self.review.sample("final", frame, state, opposing_pads(self.baseline, state.pressure))
                result = self.review.assess(self.cancelled)
            except Exception as exc:
                self.event("holding", f"Holding the mug. Review unavailable. {exc}")
            else:
                self.event("holding", "Review complete. Holding the mug.", astra_review=result)

    def process(self):
        try:
            job = self.jobs.get(timeout=0.1)
        except queue.Empty:
            if self.info["phase"] == "ready" and (
                time.monotonic() >= self.expires or self.cancelled.is_set()
            ):
                self.event("idle", "Plan expired or cancelled. Locate again.", challenge=None)
            return
        try:
            if self.cancelled.is_set():
                return
            if job == "plan-pickup":
                self.plan_pickup()
            elif job == "locate":
                self.locate()
            elif job in self.pose_paths and self.poses_enabled:
                self.presets.run(self, job)
            elif job == "move":
                self.move()
        except Exception as exc:
            observation = job in ("locate", "plan-pickup")
            phase = "stopped" if self.finished else "preview" if observation else "error"
            self.event(phase, str(exc), challenge=None)

def record_head(camera, directory, stop):
    writer = None
    last = None
    try:
        while not stop.wait(0.1):
            try:
                frame = camera.latest()
            except RuntimeError:
                continue
            if frame.timestamp == last:
                continue
            last = frame.timestamp
            if writer is None:
                h, w = frame.rgb.shape[:2]
                writer = cv2.VideoWriter(
                    str(directory / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h)
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not open the head recording")
            writer.write(frame.rgb[:, :, ::-1])
    finally:
        if writer is not None:
            writer.release()
