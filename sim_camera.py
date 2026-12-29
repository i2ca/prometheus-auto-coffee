"""An aligned head RGB-D sensor and an operator-only front view for MuJoCo."""

import base64
import threading
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from camera import camera
from engine import mj, xyz
from real_projection import (
    D435I_HEIGHT,
    D435I_PADDING,
    HEIGHT,
    WIDTH,
    d435i_from_urdf,
    d435i_projector,
)
from robot_limits import limits
from robot_signals import CameraError, Frame

# Synthetic 640×360 pinhole with the same letterboxing and camera-frame axes
# as cameras_wla_server.py. No physical calibration or station files are read.
_CONFIG = dict(zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo")
_INTRINSICS = dict(
    largura=WIDTH,
    altura=D435I_HEIGHT,
    fx=425.0,
    fy=425.0,
    cx=(WIDTH - 1) / 2,
    cy=(D435I_HEIGHT - 1) / 2,
    distorcao=[0.0] * 5,
    modelo="distortion.inverse_brown_conrady",
)
_MOUNT = d435i_from_urdf(
    dict(sensor="D435i", intrinsics=_INTRINSICS),
    Path(__file__).resolve().parent / "config/g1-d435i-mount.urdf",
)
CALIBRATION = dict(
    _MOUNT,
    mount_source="simulator_fixture",
    serial="synthetic",
    depth_aligned_to_color=True,
    depth_scale_m=0.001,
)
_R = np.asarray(_MOUNT["R_camera_tronco"])
_T = np.asarray(_MOUNT["t_camera_tronco"])


def configure(xml):
    """Install the simulated camera before compiling the MJCF."""
    # Skip duplicate collision meshes in the color and depth passes. Group 1
    # already contains the corresponding visible shells of the robot.
    for geom in xml.findall(".//body[@name='pelvis']//geom[@mesh]"):
        if geom.get("contype") != "0":
            geom.set("group", "3")
    xml.find("visual/quality").set("shadowsize", "1024")
    optical_to_gl = np.diag([1, -1, -1])
    quat = Rotation.from_matrix(_R.T @ optical_to_gl).as_quat()
    cam = xml.find(".//body[@name='torso_link']/camera[@name='head_camera']")
    cam.attrib.update(
        pos=xyz(-_R.T @ _T),
        quat=xyz(np.roll(quat, 1)),
        fovy=str(np.degrees(2 * np.arctan(D435I_HEIGHT / (2 * _INTRINSICS["fy"])))),
    )


def projector(q, frame):
    """The URDF mount is exact in this model. Use measured waist angles at capture."""
    return d435i_projector(CALIBRATION, q, frame)


def _depth_png(meters, rng):
    """Quantize each measurement to optical-axis millimeters with sub-mm noise."""
    # Synthetic repeatability model for static as well as moving scenes.
    # The standard deviation is 0.4 mm at 0.5 m, growing quadratically with range.
    near, far = limits.depth.range_mm
    valid = (meters > near / 1000) & (meters < far / 1000)
    noise_mm = rng.standard_normal(meters.shape, dtype=np.float32) * 1.6 * meters**2
    depth = np.where(valid, np.rint(meters * 1000 + noise_mm), 0).astype(np.uint16)
    ok, png = cv2.imencode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise CameraError("Could not encode simulated depth")
    return base64.b64encode(png).decode("ascii")


class SimCamera:
    """Keep each OpenGL context on its own thread and publish immutable snapshots."""

    def __init__(self, body):
        self._body = body
        self._frame = None
        self._error = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mujoco-rgbd", daemon=True)
        self._front = None
        self._front_error = None
        self._front_request = threading.Event()
        self._front_ready = threading.Event()
        self._front_expose = threading.Event()
        self._front_thread = threading.Thread(
            target=self._run_front, name="mujoco-front", daemon=True
        )

    def __enter__(self):
        self._thread.start()
        try:
            if not self._ready.wait(10):
                raise CameraError("Timed out opening the simulated camera")
            self.latest()
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        self._stop.set()
        self._front_expose.set()
        for thread in (self._thread, self._front_thread):
            if thread.ident is not None:
                thread.join()

    def __exit__(self, *_):
        self.close()

    def _run(self):
        rng = np.random.default_rng(0)
        try:
            sim = self._body.sim
            with mj.Renderer(sim.m, D435I_HEIGHT, WIDTH) as renderer:
                # Context creation can temporarily hold the interpreter lock.
                # Finish it before opening the console or allowing any motion.
                try:
                    self._front_thread.start()
                except RuntimeError as exc:
                    self._front_error = f"MuJoCo front camera unavailable: {exc}"
                else:
                    self._front_ready.wait()
                while not self._stop.is_set():
                    # Copy the scene once under the physics lock. Both render passes
                    # then share the same pose without holding up the actuator loop.
                    with self._body.lock:
                        timestamp, received = time.time(), time.monotonic()
                        renderer.update_scene(sim.d, camera="head_camera")
                    color = renderer.render()
                    renderer.enable_depth_rendering()
                    depth = renderer.render()
                    renderer.disable_depth_rendering()
                    rgb = np.pad(color, ((D435I_PADDING, D435I_PADDING), (0, 0), (0, 0)))
                    rgb.flags.writeable = False
                    self._frame = Frame(
                        rgb,
                        timestamp,
                        received,
                        config=_CONFIG.copy(),
                        intrinsics=deepcopy(_INTRINSICS),
                        depth_png=_depth_png(depth, rng),
                    )
                    # The very first pass can include shader compilation. Wait
                    # until the camera can keep a fresh frame through the next pass.
                    if self._frame.age() <= limits.telemetry.camera_age_s / 2:
                        self._ready.set()
                    # Coalesce requests. Even with several viewers the extra
                    # rendering pass cannot outpace the head RGB-D stream.
                    if self._front_request.is_set():
                        self._front_request.clear()
                        self._front_expose.set()
                    self._stop.wait(max(0.0, received + 1 / 15 - time.monotonic()))
        except Exception as exc:
            self._error = f"MuJoCo head camera failed: {exc}"
            self._ready.set()

    def _run_front(self):
        try:
            sim = self._body.sim
            # Look back along -X from above the table, leaving room for both
            # arms to spread during the transition from rest to initial pose.
            view = camera([0.19, 0, 0.98], 1.275, 180, -28)
            with mj.Renderer(sim.m, HEIGHT, WIDTH) as renderer:
                self._front_ready.set()
                while self._front_expose.wait():
                    self._front_expose.clear()
                    if self._stop.is_set():
                        return
                    with self._body.lock:
                        received = time.monotonic()
                        renderer.update_scene(sim.d, camera=view)
                    # Keep slow, software-rendered consoles responsive.
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
                    rgb = renderer.render()
                    rgb.flags.writeable = False
                    self._front = received, rgb
        except Exception as exc:
            self._front_error = f"MuJoCo front camera failed: {exc}"
        finally:
            self._front_ready.set()

    def front_rgb(self):
        """Request another spectator exposure and return a fresh one without blocking."""
        self.latest()  # The operator view cannot substitute for a failed head camera.
        if self._front_error:
            raise CameraError(self._front_error)
        self._front_request.set()
        front = self._front
        if front is None or (time.monotonic() - front[0]) * 1000 > limits.console.frame_age_ms:
            raise CameraError("Waiting for the simulated front view")
        return front[1]

    def latest(self):
        frame = self._frame
        if self._stop.is_set():
            raise CameraError("Simulated camera closed")
        if self._error:
            raise CameraError(self._error)
        if frame is None or frame.age() > limits.telemetry.camera_age_s:
            raise CameraError("No fresh simulated head image")
        return frame

    def status(self):
        try:
            frame = self.latest()
        except CameraError as exc:
            return dict(
                ok=False,
                key="head_stereo_left",
                sensor=None,
                timestamp=None,
                age_ms=None,
                error=str(exc),
            )
        return dict(
            ok=True,
            key=frame.key,
            sensor=frame.sensor,
            has_depth=bool(frame.depth_png),
            has_front=self._front_error is None,
            timestamp=frame.timestamp,
            age_ms=round(1000 * frame.age()),
            error=None,
        )
