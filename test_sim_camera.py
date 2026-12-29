"""Rendered RGB-D through the same projection and mug checks as a measured head."""

import time
from dataclasses import replace

import numpy as np
import pytest

from engine import mj
from mug_depth import depth_rim, estimate_table, level_rim
from real import project_mug
from real_camera import CameraError
from sim_body import BENCH, SimBody
from sim_camera import SimCamera, projector


def next_frame(camera, after):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        frame = camera.latest()
        if frame.received > after:
            return frame
        time.sleep(0.01)
    pytest.fail("No second simulated camera exposure")


@pytest.mark.parametrize(
    "xy, seed",
    [
        ((0.330, -0.190), (527, 256)),
        ((0.300, -0.155), (496, 288)),
    ],
)
def test_measured_mug_position_from_rendered_rgbd(xy, seed):
    # Deliberately offset visual proposals. Only the fixture and test oracle
    # know the true placement. No model calls or access to physical equipment.
    with SimBody(xy) as body, SimCamera(body) as camera:
        frame = camera.latest()
        state = body.read()
        assert camera.status()["sensor"] == frame.sensor == "D435i"
        assert frame.rgb.shape == (480, 640, 3) and not frame.rgb.flags.writeable
        assert not np.any(frame.rgb[:60]) and not np.any(frame.rgb[-60:])
        second = next_frame(camera, frame.received)
        assert second.timestamp > frame.timestamp and second.depth_png != frame.depth_png

    assert not camera.status()["ok"]
    with pytest.raises(CameraError, match="closed"):
        camera.latest()

    for capture in (frame, second):
        optics = projector(state.q, capture)
        table = estimate_table(capture, optics, seed, BENCH.mug_height_m, state.rpy)
        assert table["z_m"] == pytest.approx(BENCH.table_z_m, abs=0.001)
        wall = depth_rim(capture, optics, BENCH, seed)
        center, uv, _ = project_mug(capture, seed, BENCH, optics, depth=wall)
        rim, _ = level_rim(table, optics, uv, BENCH.mug_height_m)
        np.testing.assert_allclose(wall["xyz_m"][:2], xy, atol=0.001)
        np.testing.assert_allclose(center, xy, atol=0.002)
        np.testing.assert_allclose(rim[:2], xy, atol=0.002)


def test_mount_follows_measured_waist_and_rejects_mismatched_intrinsics():
    with SimBody() as body:
        m, d = body.sim.m, body.sim.d
        with SimCamera(body) as camera:
            original = camera.latest()
            with body.lock:
                d.qpos[12:15] = [0.12, -0.04, 0.06]
                mj.mj_forward(m, d)
                changed = time.monotonic()
            frame = next_frame(camera, changed)
            assert not np.array_equal(frame.rgb, original.rgb)
        optics = projector(body.read().q, frame)
        camera_pose = d.cam("head_camera")
        np.testing.assert_allclose(optics.position, camera_pose.xpos - d.body("pelvis").xpos)
        np.testing.assert_allclose(
            optics.rotation, camera_pose.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        )
        wrong = replace(frame, intrinsics=dict(frame.intrinsics, fx=900))
        with pytest.raises(ValueError, match="intrinsics"):
            projector(body.read().q, wrong)
