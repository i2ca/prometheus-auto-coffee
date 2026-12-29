"""Project WLA head images in the measured pelvis frame.

The ZED's servo_camera.json already accounts for inversion, eye swap, resize
and letterboxing. The D435i uses its own calibration and padding.
All positions, including the horizontal target plane, are in meters.
"""

import json
import math
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from head_vision import Camera
from robot_limits import limits

WIDTH, HEIGHT = 640, 480
PADDING = (HEIGHT - round(376 * WIDTH / 672)) // 2
D435I_HEIGHT = 360
D435I_PADDING = (HEIGHT - D435I_HEIGHT) // 2


def _active_pixel(uv, padding, sensor):
    pixel = np.asarray(uv, dtype=float)
    if (
        pixel.shape != (2,)
        or not 0 <= pixel[0] < WIDTH
        or not padding <= pixel[1] < HEIGHT - padding
    ):
        raise ValueError(f"Target outside the active {sensor} image")
    return pixel


@dataclass(frozen=True)
class ZedCamera(Camera):
    distortion: np.ndarray

    def project(self, xy, z):
        # Vectorized OpenCV distortion for the large arrays used in rim_fit.
        # cv2.projectPoints would also construct an unused Jacobian.
        uv = super().project(xy, z)
        f, center = self.K[0, 0], self.K[:2, 2]
        x, y = np.moveaxis((uv - center) / f, -1, 0)
        k1, k2, p1, p2, k3 = self.distortion
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
        return center + f * np.stack((xd, yd), axis=-1)

    def unproject(self, uv, z):
        pixel = _active_pixel(uv, PADDING, "ZED")
        # OpenCV 5 folded undistortPointsIter into undistortPoints.
        undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
        undistorted = undistort(
            pixel.reshape(1, 1, 2),
            self.K,
            self.distortion,
            R=None,
            P=self.K,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-8),
        )
        xy = super().unproject(undistorted[0, 0], z)
        if not np.allclose(self.project(xy, z), pixel, atol=0.01, rtol=0):
            raise ValueError("ZED distortion inversion failed")
        return xy


def load_camera(path, q, frame):
    """Build the camera at capture time from the measured G1 waist joint angles."""
    cfg = frame.config
    if (
        getattr(frame, "key", "head_stereo_left") != "head_stereo_left"
        or not isinstance(cfg, dict)
        or cfg.get("zed") is not True
        or cfg.get("zed_modo") != "vga"
        or cfg.get("zed_enquadramento") != "largo"
        or cfg.get("zed_invertida") is not True
        or cfg.get("cabeca_realsense_como_zed") is not False
        or frame.rgb.shape != (HEIGHT, WIDTH, 3)
    ):
        raise ValueError("Expected head_stereo_left from the inverted ZED in VGA largo mode")

    k, distortion, r_ct, t_ct = read_zed(path)
    return ZedCamera(k, *_camera_pose(q, r_ct, t_ct), distortion)


def _read_calibration(path, sensor):
    try:
        return json.loads(Path(path).expanduser().read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"Missing {sensor} camera-to-torso calibration") from exc
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read {sensor} calibration") from exc


def read_zed(path):
    """Check a ZED calibration without needing live telemetry."""
    return validate_zed(_read_calibration(path, "ZED"))


def validate_zed(data):
    """Validate an already decoded WLA servo_camera.json."""
    try:
        size = data["largura"], data["altura"]
        f, cx, cy = (data[k] for k in ("focal_px", "cx", "cy"))
        distortion = np.asarray(data["distorcao"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid ZED calibration") from exc
    if (
        size != (WIDTH, HEIGHT)
        or data.get("sensor", "ZED") != "ZED"
        or any(type(v) not in (int, float) for v in (f, cx, cy))
        or not 0 < f < math.inf
        or not 0 < cx < WIDTH
        or not PADDING < cy < HEIGHT - PADDING
        or distortion.shape != (5,)
        or distortion.dtype.kind not in "iuf"
        or not np.isfinite(distortion).all()
    ):
        raise ValueError("Invalid ZED calibration for the head camera")

    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)
    return k, distortion.astype(float), *_mount(data, "ZED")


def _mount(data, sensor):
    if data.get("R_camera_tronco") is None or data.get("t_camera_tronco") is None:
        raise ValueError(f"Missing {sensor} camera-to-torso calibration")
    r_ct = np.asarray(data["R_camera_tronco"])
    t_ct = np.asarray(data["t_camera_tronco"])
    if (
        r_ct.shape != (3, 3)
        or t_ct.shape != (3,)
        or r_ct.dtype.kind not in "iuf"
        or t_ct.dtype.kind not in "iuf"
        or not np.isfinite(r_ct).all()
        or not np.allclose(r_ct.T @ r_ct, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(r_ct), 1)
        or not 0 < np.linalg.norm(t_ct) < limits.vision.max_mount_distance_m
    ):
        raise ValueError(f"Invalid {sensor} camera-to-torso calibration")
    return r_ct, t_ct


def _camera_pose(q, r_ct, t_ct):
    # WLA g1_body29_hand14.urdf and servo_er1.torso_na_pelvis use the torso
    # after waist pitch. This origin differs from the MuJoCo torso origin.
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or q.size < 15 or not np.all(np.abs(q[12:15]) <= limits.vision.max_waist_rad):
        raise ValueError("Invalid measured waist angles")
    yaw = Rotation.from_euler("z", q[12]).as_matrix()
    torso = Rotation.from_euler("ZXY", q[12:15]).as_matrix()
    origin = yaw @ [-0.0039635, 0, 0.044]
    rotation = torso @ r_ct.T
    position = origin - rotation @ t_ct
    return position, rotation


@dataclass(frozen=True)
class D435iCamera(Camera):
    nominal_mount: bool = False

    def unproject(self, uv, z):
        return super().unproject(_active_pixel(uv, D435I_PADDING, "D435i"), z)


def _d435i_matrix(info):
    """Apply the publisher's 'largo' padding to the 640x360 color intrinsics."""
    fields = ("fx", "fy", "cx", "cy")
    if (
        not isinstance(info, dict)
        or info.get("largura") != WIDTH
        or info.get("altura") != D435I_HEIGHT
        or info.get("modelo") != "distortion.inverse_brown_conrady"
        or info.get("distorcao") != [0] * 5
        or any(type(info.get(k)) not in (int, float) for k in fields)
        or not all(math.isfinite(info[k]) for k in fields)
        or min(info["fx"], info["fy"]) <= 0
        or not 0 < info["cx"] < WIDTH
        or not 0 < info["cy"] < D435I_HEIGHT
    ):
        raise ValueError("Invalid or unsupported D435i intrinsics")
    return np.array(
        [[info["fx"], 0, info["cx"]], [0, info["fy"], info["cy"] + D435I_PADDING], [0, 0, 1]],
        dtype=float,
    )


def d435i_matrix(frame, intrinsics=None):
    """Validate the live D435i profile and optionally match a saved calibration."""
    cfg = getattr(frame, "config", None)
    if (
        getattr(frame, "key", None) != "head_stereo_left"
        or not isinstance(cfg, dict)
        or cfg.get("zed") is not False
        or cfg.get("cabeca_realsense_como_zed") is not True
        or cfg.get("cabeca_realsense_enquadramento") != "largo"
        or np.shape(getattr(frame, "rgb", None)) != (HEIGHT, WIDTH, 3)
    ):
        raise ValueError("Expected head_stereo_left from the D435i in largo mode")
    k = _d435i_matrix(getattr(frame, "intrinsics", None))
    if intrinsics is not None and not np.array_equal(k, _d435i_matrix(intrinsics)):
        raise ValueError("D435i calibration does not match live intrinsics")
    return k


def d435i_template(frame):
    """Leave the measured mount explicitly unset. This template cannot project."""
    d435i_matrix(frame)
    return dict(
        sensor="D435i",
        intrinsics=deepcopy(frame.intrinsics),
        R_camera_tronco=None,
        t_camera_tronco=None,
    )


def _d435i_intrinsics(data):
    if (
        not isinstance(data, dict)
        or data.get("sensor") != "D435i"
        or not isinstance(data.get("intrinsics"), dict)
    ):
        raise ValueError("Invalid D435i calibration")
    return data["intrinsics"]


def d435i_from_urdf(data, path):
    """Combine real color intrinsics with the G1's nominal head mount for Shadow."""
    _d435i_matrix(_d435i_intrinsics(data))
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError("Invalid G1 URDF") from exc
    joints = root.findall("./joint[@name='d435_joint']")
    if (
        root.tag != "robot" or len(joints) != 1 or joints[0].get("type") != "fixed"
        or joints[0].find("parent[@link='torso_link']") is None
        or joints[0].find("child[@link='d435_link']") is None
        or len(joints[0].findall("origin")) != 1
    ):
        raise ValueError("Expected a fixed d435_joint from torso_link to d435_link in the G1 URDF")
    origin = joints[0].find("origin")
    xyz, rpy = (np.array(origin.get(key, "").split(), dtype=float) for key in ("xyz", "rpy"))
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (xyz, rpy)):
        raise ValueError("Invalid d435_joint origin")

    # WLA rota_bracos.camera uses the link origin as the nominal optical center.
    # Convert optical right/down/forward to link forward/left/up, then invert
    # the full pose for the projector's convention p_camera = R_ct p_torso + t_ct.
    optical_to_link = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    r_ct = (Rotation.from_euler("xyz", rpy).as_matrix() @ optical_to_link).T
    profile = dict(
        data,
        R_camera_tronco=r_ct.tolist(),
        t_camera_tronco=(-r_ct @ xyz).tolist(),
        mount_source="urdf",
        mount_reference=f"{Path(path).name}#d435_joint",
    )
    # Replacing a measured pose must also remove its source geometry.
    for key in ("center_torso_m", "R_torso_camera", "reported_quaternion_xyzw",
                "reported_center_pelvis_zero_waist_m", "reported_axis_deg"):
        profile.pop(key, None)
    _mount(profile, "D435i")
    return profile


def _d435i_data(path):
    if not path:
        raise ValueError("Missing D435i camera-to-torso calibration")
    return _read_calibration(path, "D435i")


def validate_d435i(data, frame):
    """Check a decoded camera profile against live color, intrinsics and sensor identity."""
    k = d435i_matrix(frame, _d435i_intrinsics(data))
    serial = frame.intrinsics.get("serial")
    if serial is not None and data.get("serial") and str(serial) != data["serial"]:
        raise ValueError("D435i serial number does not match the calibration")
    return k, *_mount(data, "D435i"), data.get("mount_source") == "urdf"


def read_d435i(path, frame):
    """Check D435i calibration against the stream without needing body telemetry."""
    k, r_ct, t_ct, _ = validate_d435i(_d435i_data(path), frame)
    return k, r_ct, t_ct


def d435i_uses_nominal_mount(path, frame):
    """Validate the live profile and identify estimates derived from the URDF."""
    return validate_d435i(_d435i_data(path), frame)[3]


def load_d435i(path, q, frame):
    """Build the D435i projection from a private local profile."""
    return d435i_projector(_d435i_data(path), q, frame)


def d435i_projector(data, q, frame):
    """Build a projection from the selected sensor's calibration and measured waist."""
    k, r_ct, t_ct, nominal = validate_d435i(data, frame)
    return D435iCamera(k, *_camera_pose(q, r_ct, t_ct), nominal_mount=nominal)
