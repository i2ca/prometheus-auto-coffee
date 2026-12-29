"""Supervised Astra pickup station for interchangeable MuJoCo and G1 I/O."""

import argparse
import base64
import json
import queue
import secrets
import signal
import threading
import time
import webbrowser
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import head_vision
import real_policy
import scene_vision
from approach_check import ApproachCheck
from gpt_cli import dump
from mug_depth import depth_rim, estimate_table, level_rim
from pickup_review import PickupReview
from real_motion import (
    MotionTrace,
    MugPlan,
    check_pose,
    pickup_start_readings,
    right_at_rest,
    right_pose,
    run_trial,
    start_pose_issues,
    unchanged,
)
from rim_fit import AmbiguousRim, WeakRimEdges, refine
from robot_io import configure_robot, open_robot
from robot_limits import limits
from robot_signals import Frame, contact_kpa
from stages import ALL_STAGES, STAGES
from station import Console

DEMO = Path(__file__).resolve().parent / "demo/head"
SIMULATIONS = {f"/api/simulate/{n}": n for n in ALL_STAGES}
GPT_SIMULATIONS = {f"/api/simulate-gpt/{n}": n for n in ALL_STAGES}
COFFEE_ACTIONS = {f"/api/coffee/{key}": key for key in ("initial", "rest", *ALL_STAGES)}
GPT_HELP = "Choose a task or run all five. GPT-6.3 sees only simulated images."
SIM_METRICS = {
    1: ("cup_mm", "Mug lift", "mm"),
    2: ("error_mm", "Center offset", "mm"),
    3: ("stroke_mm", "Switch travel", "mm"),
    4: ("lift_mm", "Kettle lift", "mm"),
    5: ("received_ml", "Water in mug", "mL"),
}


class RecordedHead:
    """Offline UI fixture with the archived model observation. No robot sockets."""

    def __init__(self):
        self.image = np.array(
            Image.open(DEMO / "nominal-input.png").convert("RGB").resize((640, 480))
        )
        saved = json.loads((DEMO / "nominal.json").read_text())
        self.reply = saved["raw_reply"]
        self.rim = saved["targets"]["mug"]
        self.original = self.image
        for key in ("u", "v"):
            self.reply["mug"][key] = round(self.reply["mug"][key] * 640 / 960)

    def latest(self):
        return Frame(self.image, time.time(), time.monotonic())

    def status(self):
        return dict(ok=True, age_ms=0, error=None)


def mug_guide(setup, camera):
    """Project the planner's XY bounds at rim height, independent of detection."""
    x0, x1 = limits.workspace.mug_x_m
    y0, y1 = limits.workspace.mug_y_m
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    edge = np.linspace(corners, np.roll(corners, -1, axis=0), 12, endpoint=False, axis=1)
    pixels = camera.project(edge.reshape(-1, 2), setup.table_z_m + setup.mug_height_m)
    if not np.isfinite(pixels).all():
        raise ValueError("Invalid mug guide projection")
    return pixels.round(1).tolist()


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
        expected = "real" if args.real else "sim" if args.sim else None
        if (robot.backend if robot else None) != expected:
            raise ValueError("Robot I/O does not match the selected session")
        self.robot = robot
        self.camera = robot.camera if robot else RecordedHead()
        self.bridge = robot.body if robot else None
        self.presets = robot.presets if robot else None
        self.pose_paths = self.presets.POSES if self.presets else ()
        self.bench = args.bench
        self.guide_enabled = args.guide
        self.review_enabled = args.review
        self.coffee_console = args.coffee_console
        self.directory = directory
        self.lock = threading.RLock()
        self.jobs = queue.SimpleQueue()
        self.cancelled = threading.Event()
        self.sim_cancel = threading.Event()
        self.coffee_frame = None
        self.coffee_sequence = 0
        self.heartbeat_received = threading.Event()
        self.execute = args.execute
        self.pose_only = args.initial_pose
        self.pickup = args.pickup
        self.level_table = self.pickup and (not self.execute or getattr(args, "level_table", False))
        self.poses_enabled = self.presets is not None and (
            args.enable_poses or self.pose_only or (self.pickup and self.execute)
        )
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
        self.pickup_reference = None
        self.info = dict(
            mode="gpt" if args.dashboard_gpt else "demo" if args.dashboard_demo else "pose" if self.pose_only else
                 "pose_plan" if args.enable_poses else
                 "execute" if self.execute else "shadow",
            robot="MuJoCo" if args.dashboard_gpt else "Recorded head camera" if args.dashboard_demo else self.robot.label,
            backend=self.robot.backend if self.robot else None,
            review_enabled=args.review,
            guide_enabled=args.guide,
            observation_count=0,
            control_limits=dict(
                **vars(limits.console),
                max_observations=limits.vision.max_observations,
                measured_height_mm=limits.station.measured_height_mm,
                height_agreement_mm=limits.station.height_agreement_mm,
            ),
            tasks=[title for _, title in STAGES],
            coffee_console=args.coffee_console,
            pickup=args.pickup,
            level_table=self.level_table,
            poses_enabled=self.poses_enabled,
            simulation=None,
            events=[],
            challenge=None,
            progress=0,
        )
        self.event(
            "idle",
            GPT_HELP if args.dashboard_gpt else
            "Check the measured right arm pose. Capture a new mug observation from the initial pose."
            if self.pickup else
            "Check the workspace and the physical stop before requesting a pose."
            if self.pose_only else "Inspect the saved mug pickup scene."
            if args.dashboard_demo else "Find the mug center before planning a pickup.",
        )

    def event(self, phase, message, **values):
        with self.lock:
            if (self.execute or self.poses_enabled) and self.cancelled.is_set() and phase != "stopped":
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
            if not ((self.execute or self.poses_enabled) and self.cancelled.is_set()):
                self.info.update(values)

    def snapshot(self):
        camera = self.camera.status()
        try:
            if self.bridge is None:
                raise RuntimeError("Offline demo")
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
            if self.pickup:
                bridge["right_pose"] = right_pose(s)
                bridge["pickup_start"] = pickup_start_readings(s)
                bridge["start_issues"] = start_pose_issues(s, initial_pose=True, check_support=self.execute)
            elif not self.execute:
                bridge["start_issues"] = start_pose_issues(s, shadow=True)
                bridge["right_at_rest"] = right_at_rest(s)
            if "start_issues" in bridge:
                bridge["base_tilt"] = dict(peak=float(np.max(np.abs(s.rpy[:2]))),
                                           limit=limits.posture.base_tilt_rad)
            if s.thermal is not None:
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
        if self.bridge is not None and not self.pose_only and camera["ok"]:
            try:
                frame = self.camera.latest()
                issues = self.robot.planning_issues(frame, bridge["ok"], notes=notes)
                if not issues and frame.sensor == "D435i":
                    try:
                        cam = self.robot.projector(s.q, frame)
                        if not cam.nominal_mount:
                            setup = self.bench
                            surface = (self.info.get("depth_check") or {}).get("surface")
                            if surface and self.level_table:
                                cam = replace(cam, rotation=np.asarray(surface["correction"]) @ cam.rotation)
                                setup = replace(setup, table_z_m=surface["level_z_m"])
                            camera["mug_guide"] = mug_guide(setup, cam)
                    except (ValueError, OSError, OverflowError):
                        notes.append("Rim placement guide unavailable.")
            except RuntimeError:
                camera = self.camera.status()
        with self.lock:
            pose_block = ""
            pickup_blocks = []
            if self.pickup:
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
                elif (self.info["phase"] in ("idle", "reported", "preview")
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
            if self.pose_only and self.info["phase"] in ("idle", "reported") and not self.cancelled.is_set():
                try:
                    self.presets.check_inputs(self.camera, self.bridge)
                except (RuntimeError, ValueError) as exc:
                    pose_block = str(exc)
                    self.info["challenge"] = None
                else:
                    if not self.info["challenge"] or time.monotonic() >= self.expires:
                        self.info["challenge"] = secrets.token_urlsafe(32)
                        self.expires = time.monotonic() + limits.station.plan_ttl_s
            data = dict(self.info, camera=camera, bridge=bridge, planning_issues=issues, pickup_notes=notes,
                        pose_block=pose_block, pose_challenge=self.pose_challenge, pickup_blocks=pickup_blocks)
            if self.reference_frame is not None:
                data["reference"] = dict(timestamp=self.reference_frame.timestamp,
                                         final=self.reference_final)
            if data["phase"] in ("deciding", "locating", "inspecting", "reviewing"):
                data["decision_s"] = time.monotonic() - self.phase_started
            return data

    def _check_pose_request(self, path=None, *, verify_depth=False):
        if not self.poses_enabled or self.finished or self.cancelled.is_set():
            raise RuntimeError("No physical pose session")
        state = self.presets.check_inputs(self.camera, self.bridge, verify_depth=verify_depth)
        origin = right_pose(state)
        if not (origin in ("rest", "initial") and
                (path is None or path == ("/api/initial-pose" if origin == "rest" else "/api/rest-pose"))):
            raise RuntimeError("Unexpected measured start for this pose request.")
        if origin == "initial":
            check_pose(state, initial_pose=True)

    def _invalidate_pickup(self):
        self.pose_challenge = None
        self.reference_frame = None
        self.plan = self.plan_sensor = self.review = self.approach = None
        self.info.update(challenge=None, observation_count=0, astra_review=None, guide_status=None,
                         target=None, duration_s=None, objects=[], skills=None, primitives=None,
                         depth_check=None, step=None, progress=0, close_heights=None,
                         close_target_mm=None, planned_heights=None)

    def _check_pickup_plan(self):
        # The preflighted primitives must still match the proposal shown to
        # the operator, both at consent and before the first motion.
        if (not self.execute or self.plan is None or self.plan.shadow or not self.plan.primitives
                or self.info.get("primitives") != [c.as_dict() for c in self.plan.primitives]):
            raise RuntimeError("No approved GPT pickup plan")

    def command(self, path, challenge=None, *, measured_mm=None):
        now = time.monotonic()
        with self.lock:
            phase = self.info["phase"]
            if path == "/api/stop" and (self.execute or self.poses_enabled):
                self.pose_challenge = None
                self.cancelled.set()
                self.lease_until = 0
                self.finished = True
                self.info.update(challenge=None, phase="stopped",
                                 message="Stop requested. Verify the bridge latch and the robot.")
                if self.bridge is not None:
                    self.bridge.request_stop()
                return
            if self.pickup:
                if path in self.pose_paths:
                    if (phase not in ("idle", "reported", "preview") or not challenge
                            or challenge != self.pose_challenge or now >= self.pose_until):
                        raise RuntimeError("Pose command unavailable or expired")
                    self._check_pose_request(path)
                    self._invalidate_pickup()
                    self.info.update(phase="checking", message="Checking the Jetson panel…")
                    self.expires = min(self.pose_until, now + limits.station.preset_dispatch_s)
                    self.jobs.put(path)
                    return
                if path not in ("/api/locate", "/api/plan-pickup", "/api/start", "/api/heartbeat"):
                    raise RuntimeError("This console supports only stage 1 observations and controls.")
                if phase in ("checking", "unconfirmed", "rejected", "stopped", "finished", "error"):
                    raise RuntimeError("Inspect the robot and the panel before continuing.")
            if self.pose_only:
                if (
                    path not in self.pose_paths or phase not in ("idle", "reported")
                    or not self.execute or self.cancelled.is_set()
                    or not challenge or challenge != self.info["challenge"] or now >= self.expires
                ):
                    raise RuntimeError("Pose unavailable or confirmation expired")
                self.presets.check_inputs(self.camera, self.bridge)
                self.reference_frame = None
                self.info.update(phase="checking", challenge=None, message="Checking the Jetson panel…")
                self.expires = min(self.expires, now + limits.station.preset_dispatch_s)
                self.jobs.put(path)
                return
            sim_busy = (self.info["simulation"] or {}).get("running")
            if self.coffee_console:
                if self.execute or self.pose_only:
                    raise RuntimeError("The coffee console requires read-only hardware access.")
                if path == "/api/coffee/stop" and sim_busy:
                    self.sim_cancel.set()
                    return
                if path in COFFEE_ACTIONS:
                    if sim_busy or phase in ("locating", "inspecting", "planning"):
                        raise RuntimeError("Wait for the current task to finish.")
                    self.sim_cancel.clear()
                    self.coffee_frame = None
                    self.info["simulation"] = dict(action=COFFEE_ACTIONS[path], running=True,
                                                   message="Starting MuJoCo…")
                    self.jobs.put(path)
                    return
                if path not in ("/api/locate", "/api/scene"):
                    raise RuntimeError("Only simulation and read-only observations are available.")
            if path in ("/api/mode/gpt", "/api/mode/demo"):
                if self.robot is not None or self.bridge is not None or self.execute or sim_busy or phase == "locating":
                    raise RuntimeError("Mode changes require an idle simulator console.")
                gpt = path == "/api/mode/gpt"
                self.camera.image = self.camera.original
                self.event("idle", GPT_HELP if gpt else "Inspect the saved mug pickup scene.",
                           mode="gpt" if gpt else "demo", robot="MuJoCo" if gpt else "Recorded head camera",
                           target=None, sim_time_s=None, progress=0, step=None, current_stage=None, simulation=None)
                return
            if self.info["mode"] == "gpt":
                if self.execute or self.robot is not None or self.bridge is not None:
                    raise RuntimeError("Simulation cannot access the physical station.")
                if path == "/api/cancel-simulation" and sim_busy:
                    self.sim_cancel.set()
                    return
                if path not in GPT_SIMULATIONS or sim_busy:
                    raise RuntimeError("Choose one GPT simulation at a time.")
                self.sim_cancel.clear()
                self.info.update(phase="simulating", message="Starting MuJoCo…", target=None,
                                 progress=0, step=None, current_stage=1, sim_time_s=None,
                                 simulation=dict(stage=GPT_SIMULATIONS[path], running=True))
                self.jobs.put(path)
                return
            if path in SIMULATIONS:
                if self.execute or phase in ("locating", "inspecting", "planning", "moving"):
                    raise RuntimeError("Simulations require an idle Demo or Shadow session.")
                if sim_busy:
                    raise RuntimeError("A simulation is already running.")
                stage = SIMULATIONS[path]
                self.info["simulation"] = dict(stage=stage, running=True)
                self.jobs.put(path)
                return
            if path == "/api/heartbeat" and self.finished and self.info["challenge"] is None:
                # A last browser heartbeat may arrive while the bridge confirms
                # its stop. It must neither renew control nor obscure the result.
                return
            if path in ("/api/locate", "/api/scene") or (self.pickup and path == "/api/plan-pickup"):
                if sim_busy:
                    raise RuntimeError("Wait for the simulation to finish.")
                scene = path == "/api/scene"
                if scene and (self.execute or self.bridge is None):
                    raise RuntimeError("Scene inspection requires Shadow mode")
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
                if self.pickup:
                    self._invalidate_pickup()
                self.cancelled.clear()
                self.reference_frame = None
                self.phase_started = now
                self.info.update(
                    phase="inspecting" if scene else "locating",
                    message="Preparing the camera frame…",
                    target=None, objects=[], challenge=None, duration_s=None,
                )
                self.jobs.put("plan-pickup" if plan_pickup else "scene" if scene else "locate")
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
                if self.pickup:
                    self._check_pickup_plan()
                self.heartbeat_received.clear()
                self.lease_until = now + limits.station.heartbeat_lease_s
                self.info["phase"] = "moving"
                self.jobs.put("move")
            elif path == "/api/heartbeat" and phase == "moving" and now < self.lease_until:
                self.lease_until = now + limits.station.heartbeat_lease_s
                self.heartbeat_received.set()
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
                           depth_check=None, challenge=None)
                deadline = time.monotonic() + limits.station.new_image_timeout_s
                while self.camera.latest().timestamp <= previous.timestamp:
                    if self.cancelled.wait(0.01) or time.monotonic() >= deadline:
                        raise RuntimeError("No new head image. Planning cancelled.")
        raise RuntimeError("Observation limit reached. No plan.")

    def locate(self, *, scene=False, plan_pickup=False):
        self.plan = None
        self.attempt += 1
        folder = self.directory / f"capture-{self.attempt:02d}"
        folder.mkdir()
        if self.bridge is not None:
            observed = self.robot.observe()
            frame, start = observed.frame, observed.state
        else:
            frame = self.camera.latest()
        if plan_pickup and (not self.pickup or self.bridge is None or scene):
            raise RuntimeError("A pickup requires fresh Prometheus camera and joint feedback")
        if self.bridge is not None:
            with self.lock:
                self.reference_frame = frame
                self.reference_final = False
        if scene:
            self.event("inspecting", "Identifying visible objects with GPT-6.3…")
            objects = scene_vision.inspect_scene(frame.rgb, folder)
            if self.cancelled.is_set():
                raise RuntimeError("Inspection cancelled")
            self.event(
                "preview",
                f"GPT-6.3 reported {len(objects)} objects in one frame. Markers do not track.",
                objects=objects,
            )
            return
        if self.bridge is None:
            from engine import build
            rim = self.camera.rim
            xyz = np.array([*rim["xy_m"], rim["plane_z_m"]]) - build().body("pelvis").pos
            uv, score = head_vision.pixel(frame.rgb, "mug", self.camera.reply)
            self.event(
                "preview",
                "The crosshair marks the recorded GPT-6.3 detection.",
                target=dict(uv=uv.tolist(), confidence=score, xyz_m=xyz.tolist()),
            )
            return

        issues = self.robot.planning_issues(frame, start is not None)
        if self.pickup:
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
        action = "Plan pickup" if plan_pickup else "Locate mug"
        self.event("locating", f"{action} · Locating the mug rim with GPT-6.3…")
        uv, score = head_vision.locate_gpt(frame.rgb, "mug", out=folder)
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
        if self.pickup and frame.sensor == "D435i":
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
        if self.pickup and not plan_pickup:
            self.event("preview", "Rim estimated. Plan pickup will capture a fresh image at the measured initial pose.")
            return
        if self.execute and depth is None and support < limits.vision.min_support:
            self.event("preview", f"Estimated rim position only. {support:.0%} edge visibility "
                       f"is below the {limits.vision.min_support:.0%} required for planning.")
            return
        if setup.contact_kpa is None and (self.execute or setup.shadow_contact_kpa is None):
            self.event("preview", "Rim coordinates only. Validate the Dex3 contact threshold before planning.")
            return
        self.update(message="Checking the current pose and arm path…")
        current = self.bridge.read()
        unchanged(start, current)
        requested = None
        if plan_pickup:
            check_pose(current, initial_pose=True, check_support=self.execute)
            x0, x1 = limits.workspace.mug_x_m
            y0, y1 = limits.workspace.mug_y_m
            if not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                raise ValueError("Rim center outside right-hand test area. Check placement inside the yellow outline.")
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
            "Check the empty mug and clear workspace. Request a 55 mm lift. The stop may reduce grip.",
            challenge=secrets.token_urlsafe(24),
        )

    def _repeat_observation(self, start, captured, target):
        """A model decision may take seconds. Reacquire both observations before use."""
        current = self.bridge.read()
        unchanged(start, current)
        if self.pickup:
            check_pose(current, initial_pose=True, check_support=self.execute)
            if self.cancelled.is_set() or (self.execute and not current.ready):
                raise RuntimeError("Pickup cancelled or bridge interlock active")
        frame = self.camera.latest()
        if self.execute and self.pickup:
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
        if self.pickup and frame.timestamp <= captured.timestamp:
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
        elif self.execute and self.pickup:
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

    def move(self):
        trace = MotionTrace()
        self.finished = True
        try:
            self.guard()
            if self.pickup:
                self._check_pickup_plan()
            if not self.heartbeat_received.wait(limits.station.heartbeat_lease_s):
                raise RuntimeError("Dashboard heartbeat not confirmed. No motion started.")
            self.guard()
            self.recheck()
            self.event("moving", "Supervise the pickup. Use Stop or Escape to stop.")
            self.guard()

            def capture(phase, state, pads):
                self.review.sample(phase, self.camera.latest(), state, pads)

            def guide(state, *, request, closing):
                if request:
                    self.approach.submit(self.camera.latest(), state)
                self.approach.check(closing=closing)
                self.update(guide_status=self.approach.status)

            if self.approach:
                self.approach.start()
            run_trial(self.plan, self.bridge, self.guard, self.update,
                      capture=capture if self.review else None, trace=trace,
                      guide=guide if self.approach else None)
        finally:
            if self.approach:
                self.approach.cancel()
            # Heartbeats end with the last command. Keep this distinct from
            # an operator stop while waiting for the v3 latch acknowledgment.
            self.update(challenge=None, phase="latching", message="Verifying the bridge stop…")
            if self.bridge.armed and not self.bridge.stop():
                raise RuntimeError(
                    "Stop not confirmed. Check the robot and physical emergency stop."
                )
            try:
                trace.save(self.directory / "motion.npz")
            except OSError as exc:
                print(f"Could not save telemetry: {exc}", flush=True)
            if self.plan is not None and self.plan.height_samples:
                try:
                    dump(self.directory / "hand-heights.json",
                         dict(reference="mm above configured table, encoder FK",
                              close_target_mm=self.plan.close_height_mm,
                              samples=self.plan.height_samples))
                except OSError as exc:
                    print(f"Could not save hand heights: {exc}", flush=True)
        if not self.cancelled.is_set() and self.robot.backend == "real":
            from task_hardware import save_pickup_reference
            from task_machine import Blocked

            try:
                self.pickup_reference = save_pickup_reference(self.robot, self.directory)
                print(f"Measured pose for external verification: {self.pickup_reference}", flush=True)
            except (Blocked, OSError, RuntimeError) as exc:
                print(f"No usable pickup reference: {exc}", flush=True)
        if self.review and not self.cancelled.is_set():
            # The station has latched the stop. The model now sees evidence,
            # never an opportunity to command another movement.
            self.event("reviewing", "Stop confirmed. Astra is reviewing the recorded pickup…")
            try:
                frame = self.review.final_frame(self.camera, self.cancelled)
                self.review.sample("final", frame, self.bridge.telemetry(), self.info.get("contact_kpa"))
                result = self.review.assess(self.cancelled)
            except Exception as exc:
                self.event("finished", f"Stop confirmed. Review unavailable. {exc}", progress=1)
                return
            self.update(astra_review=result)
        self.event(
            "finished", "Lift command ended. Stop confirmed. Verify the mug is still held before proceeding.", progress=1
        )

    def simulate(self, stage, *, gpt=False):
        """Run a fresh MuJoCo episode, keeping simulation results out of the live plan."""
        try:
            from run import Episode

            folder = self.directory / f"simulation-{time.time_ns()}"
            if gpt:
                from sim_dashboard import run_gpt
                report = run_gpt(self, Episode(folder, "gpt"), stage)
            else:
                report = Episode(folder, "local").run(through=stage)[-1]
            key, label, unit = SIM_METRICS[stage]
            result = dict(passed=report["passed"], metric=f"{label} {report[key]:.2f} {unit}")
        except Exception as exc:
            print(f"Simulation failed: {exc}", flush=True)
            result = dict(passed=False, metric="See the local station log.")
        if gpt:
            if self.sim_cancel.is_set():
                result = dict(passed=False, cancelled=True, metric="Stopped by operator.")
            phase = "cancelled" if result.get("cancelled") else "complete" if result["passed"] else "error"
            self.event(phase, f"Simulation {phase}. " + result["metric"],
                       progress=1 if result["passed"] else self.info["progress"], step=None,
                       simulation=dict(stage=stage, running=False, **result))
        else:
            self.update(simulation=dict(stage=stage, running=False, **result))

    def publish_coffee_frame(self, rgb, message):
        ok, jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("Simulation image unavailable")
        with self.lock:
            self.coffee_sequence += 1
            self.coffee_frame = jpeg.tobytes()
            self.info["simulation"] = dict(self.info["simulation"], frame=self.coffee_sequence,
                                           message=message)

    def coffee_action(self, action):
        try:
            from sim_dashboard import run_coffee

            result = run_coffee(action, self.directory, self.sim_cancel, self.publish_coffee_frame)
            passed = True
        except Exception as exc:
            print(f"MuJoCo: {exc}", flush=True)
            result, passed = "Simulation failed. See the DGX terminal.", False
        with self.lock:
            cancelled = self.sim_cancel.is_set()
            self.info["simulation"] = dict(self.info["simulation"], running=False,
                                           passed=passed and not cancelled, cancelled=cancelled,
                                           message="Simulation stopped." if cancelled else result)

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
            if job in COFFEE_ACTIONS and self.coffee_console and not self.execute:
                self.coffee_action(COFFEE_ACTIONS[job])
            elif job in GPT_SIMULATIONS and self.robot is None and not self.execute and self.bridge is None:
                self.simulate(GPT_SIMULATIONS[job], gpt=True)
            elif job in SIMULATIONS and not self.execute:
                self.simulate(SIMULATIONS[job])
            elif job == "plan-pickup":
                self.plan_pickup()
            elif job in ("locate", "scene"):
                self.locate(scene=job == "scene")
            elif job in self.pose_paths and self.poses_enabled:
                self.presets.run(self, job)
            elif job == "move":
                self.move()
        except Exception as exc:
            observation = self.pickup and job in ("locate", "plan-pickup")
            phase = "stopped" if self.finished else "preview" if observation else "error"
            self.event(phase, str(exc), challenge=None)


def parse(argv=None):
    parser = argparse.ArgumentParser(
        prog="./prometheus", description=__doc__, allow_abbrev=False
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="MuJoCo RGB-D and joint I/O (pickup default)")
    mode.add_argument(
        "--real", action="store_true", help="Read the real head camera and bridge, stage 1 only"
    )
    mode.add_argument(
        "--dashboard-demo", action="store_true", help="Try the console with an offline recording"
    )
    mode.add_argument(
        "--dashboard-gpt", action="store_true", help="GPT-6.3 controls a MuJoCo robot only"
    )
    parser.add_argument(
        "--robot-host",
        type=str,
        default=None,
        help="Jetson IPv4 address (default 192.168.123.164)",
    )
    parser.add_argument(
        "--port", type=int, default=8091, help="Local dashboard port (default %(default)s)"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="Override the sensor-specific calibration in config/local/",
    )
    parser.add_argument(
        "--bench", type=Path, help="Measured bench JSON (Shadow default config/local/bench.json)"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Enable supervised controls on the selected robot"
    )
    parser.add_argument(
        "--initial-pose", action="store_true",
        help="Dedicated session for initial and rest poses. Requires --real --execute",
    )
    window = parser.add_mutually_exclusive_group()
    window.add_argument(
        "--headless", action="store_true", help="No desktop window (default for the console)"
    )
    window.add_argument("--open-browser", action="store_true", help="Open the local console")
    parser.add_argument(
        "--video", action="store_true", help="Record head frames in the run directory"
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--through", type=int, choices=(1,), help="Stop after the mug trial")
    stage.add_argument("--stages", type=int, choices=(1,), help="Only stage 1 is supported")
    parser.add_argument("--list-stages", action="store_true", help="Preview without connecting")
    parser.add_argument("--coffee-console", action="store_true",
                        help="Show local MuJoCo controls alongside read-only Prometheus data")
    parser.add_argument("--pickup", action="store_true",
                        help="Use the shared Astra pickup controller")
    parser.add_argument("--level-table", action="store_true",
                        help="Use level-table depth and IMU alignment for supervised pickup")
    parser.add_argument("--enable-poses", action="store_true",
                        help="Enable supervised physical Jetson poses alongside read-only pickup planning")
    parser.add_argument("--cup", nargs=2, type=float, metavar=("X", "Y"),
                        help="Set simulated mug placement in pelvis meters (I/O only)")
    parser.add_argument("--guide", action="store_true",
                        help="Require an additional Astra decision before finger closure")
    parser.add_argument("--review", action="store_true",
                        help="Send a montage and sensor samples to Astra after the stop is confirmed")
    args = parser.parse_args(argv)
    if args.pickup and not (args.real or args.dashboard_demo or args.dashboard_gpt):
        args.sim = True
    if not (args.sim or args.real or args.dashboard_demo or args.dashboard_gpt):
        parser.error("Choose --pickup, --real or a dashboard mode")
    if args.sim:
        if not args.pickup or args.enable_poses or args.initial_pose or args.coffee_console:
            parser.error("--sim is for the pickup controller only, without Jetson presets")
        if args.robot_host is not None or args.calibration or args.bench:
            parser.error("The simulated robot cannot use a Jetson address or private profiles")
        if args.cup and not (0.25 <= args.cup[0] <= 0.65 and abs(args.cup[1]) <= 0.40):
            parser.error("Place the simulated mug on the tabletop in meters")
    elif args.cup is not None:
        parser.error("--cup is available only on the simulated robot")
    if (args.review or args.guide) and not (args.pickup and args.execute):
        parser.error("--guide and --review require pickup --execute")
    if args.pickup and not args.headless:
        args.open_browser = True
    if args.level_table and not (args.pickup and args.execute):
        parser.error("--level-table requires pickup --execute")
    if args.enable_poses and (not args.pickup or args.execute):
        parser.error("--enable-poses requires --pickup and excludes pickup execution")
    if args.pickup and (not (args.real or args.sim) or args.initial_pose or args.coffee_console):
        parser.error("--pickup requires --sim or --real without a separate demo or pose session")
    if args.coffee_console and (not args.real or args.execute or args.initial_pose):
        parser.error("--coffee-console requires --real with motor commands disabled")
    if args.execute and not args.initial_pose and not args.pickup:
        parser.error("Direct physical motion requires ./prometheus pickup --real --execute")
    if not 0 <= args.port < 65536:
        parser.error("Invalid dashboard port")
    if args.initial_pose:
        if not (args.real and args.execute):
            parser.error("--initial-pose requires --real --execute")
        if args.bench or args.calibration or args.through or args.stages:
            parser.error("Initial pose is a separate session. Omit mug trial options.")
    elif args.execute:
        if args.bench or args.calibration:
            parser.error("The supervised trial uses only the confirmed config/local station profiles")
    try:
        configure_robot(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return args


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


def run_station(args, *, handoff=False):
    """End a supervised handoff only after a latched stop. No automatic rearm."""
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    print(
        "MuJoCo · GPT-6.3 · No physical robot" if args.dashboard_gpt else
        "Prometheus · Real poses with operator confirmation · Pickup planning only"
        if args.enable_poses else "Prometheus · Initial and rest poses · Operator confirmation required"
        if args.initial_pose else f"Stage 1 · {STAGES[0][1]} · "
        + (
            "MuJoCo RGB-D / supervised simulation" if args.sim and args.execute else
            "MuJoCo RGB-D / motion disabled" if args.sim else
            "Offline replay"
            if args.dashboard_demo
            else "Supervised physical trial"
            if args.execute
            else "Real camera / motion disabled"
        ),
        flush=True,
    )
    if args.list_stages:
        return
    prefix = "real" if args.real else "sim" if args.sim else "dashboard"
    directory = Path("runs") / f"{prefix}-{time.time_ns()}"
    directory.mkdir(parents=True, mode=0o700)
    print(f"Logs: {directory}", flush=True)
    with ExitStack() as stack:
        robot = stack.enter_context(open_robot(args, directory)) if args.real or args.sim else None
        station = Station(robot, args, directory)
        console = stack.enter_context(Console(station, args.port))
        print(f"Operator console: {console.url}", flush=True)
        if args.open_browser:
            webbrowser.open(console.url)
        if args.video:
            stop = threading.Event()
            video = threading.Thread(
                target=record_head, args=(station.camera, directory, stop), daemon=True
            )
            video.start()
            stack.callback(video.join, 2)
            stack.callback(stop.set)
        try:
            while True:
                station.process()
                if handoff and station.finished:
                    if station.info["phase"] == "finished" and not station.cancelled.is_set():
                        return station.pickup_reference
                    return None
        except KeyboardInterrupt:
            station.cancelled.set()


if __name__ == "__main__":
    # Legacy station shortcuts launch this file directly, outside launcher.dispatch.
    from cli_config import DEFAULT_FILE, load
    from robot_limits import session_limits

    with session_limits(load(DEFAULT_FILE)["limits"]):
        run_station(parse())
