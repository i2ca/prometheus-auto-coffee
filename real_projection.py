"""Project the WLA server's unrectified ZED image in the measured pelvis frame.

The input is the team's servo_camera.json from wla/grava_servo_camera.py.
It already accounts for the inverted camera, eye swap, resize and letterboxing.
All positions, including the horizontal target plane, are in meters.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from head_vision import Camera

WIDTH, HEIGHT = 640, 480
PADDING = (HEIGHT - round(376 * WIDTH / 672)) // 2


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
        pixel = np.asarray(uv, dtype=float)
        if (
            pixel.shape != (2,)
            or not 0 <= pixel[0] < WIDTH
            or not PADDING <= pixel[1] < HEIGHT - PADDING
        ):
            raise ValueError("Target outside the active ZED image")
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

    try:
        data = json.loads(Path(path).expanduser().read_text())
        size = data["largura"], data["altura"]
        f, cx, cy = (float(data[k]) for k in ("focal_px", "cx", "cy"))
        distortion = np.asarray(data["distorcao"], dtype=float)
        r_ct = np.asarray(data["R_camera_tronco"], dtype=float)
        t_ct = np.asarray(data["t_camera_tronco"], dtype=float)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read ZED calibration at {path}: {exc}") from exc
    if (
        size != (WIDTH, HEIGHT)
        or not 0 < cx < WIDTH
        or not PADDING < cy < HEIGHT - PADDING
        or distortion.shape != (5,)
        or not np.isfinite(distortion).all()
        or r_ct.shape != (3, 3)
        or t_ct.shape != (3,)
        or not 0 < np.linalg.norm(t_ct) < 1
    ):
        raise ValueError("Invalid ZED calibration for the head camera")

    # WLA g1_body29_hand14.urdf and servo_er1.torso_na_pelvis use the torso
    # after waist pitch. This origin differs from the MuJoCo torso origin.
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or q.size < 15 or not np.all(np.abs(q[12:15]) <= [2.618, 0.52, 0.52]):
        raise ValueError("Invalid measured waist angles")
    yaw = Rotation.from_euler("z", q[12]).as_matrix()
    torso = Rotation.from_euler("ZXY", q[12:15]).as_matrix()
    origin = yaw @ [-0.0039635, 0, 0.044]
    rotation = torso @ r_ct.T
    position = origin - rotation @ t_ct
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    return ZedCamera(k, position, rotation, distortion)
