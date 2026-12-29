"""Rendered RGB-D through the same projection and mug checks as a measured head."""

import time
from dataclasses import replace

import numpy as np
import pytest

from engine import mj
from mug_depth import depth_rim, estimate_table, level_rim, observe_mug_height
from real import project_mug
from real_camera import CameraError
from real_projection import HEIGHT, WIDTH
from robot_limits import limits
from robot_signals import Frame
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


def test_front_is_on_demand_and_keeps_head_rgbd_active():
    with SimBody() as body, SimCamera(body) as camera:
        assert camera.status()["has_front"] and camera.status()["has_depth"]
        current = camera.latest()
        assert camera._front is None
        # Even with the scene lock unavailable, an HTTP thread never waits
        # for the renderer. It requests the next exposure and falls back.
        with body.lock, pytest.raises(CameraError, match="Waiting"):
            camera.front_rgb()
        deadline = time.monotonic() + 5
        while True:
            try:
                front = camera.front_rgb()
                break
            except CameraError as exc:
                if "Waiting" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
        assert front.shape == (HEIGHT, WIDTH, 3)
        assert front.dtype == np.uint8 and not front.flags.writeable
        assert np.any(front[:60]) and np.any(front[-60:])
        head = next_frame(camera, current.received)
        assert head.depth_png and head.depth_png != current.depth_png
        assert not np.any(head.rgb[:60]) and not np.any(head.rgb[-60:])
    with pytest.raises(CameraError, match="closed"):
        camera.front_rgb()


def test_stale_front_view_rejected_even_with_a_fresh_head():
    camera = SimCamera(None)
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    now = time.monotonic()
    camera._frame = Frame(rgb, time.time(), now)
    camera._front = (now - limits.console.frame_age_ms / 1000 - 1, rgb)
    with pytest.raises(CameraError, match="Waiting"):
        camera.front_rgb()
    assert camera._front_request.is_set()


def test_unavailable_front_renderer_leaves_the_head_online(monkeypatch):
    renderer = mj.Renderer

    def head_only(model, height, width):
        if height == HEIGHT:
            raise RuntimeError("No second context")
        return renderer(model, height, width)

    monkeypatch.setattr(mj, "Renderer", head_only)
    with SimBody() as body, SimCamera(body) as camera:
        assert not camera.status()["has_front"]
        with pytest.raises(CameraError, match="No second context"):
            camera.front_rgb()
        assert next_frame(camera, camera.latest().received).depth_png


@pytest.mark.parametrize(
    "xy, seed",
    [
        ((0.265, -0.055), (404, 309)),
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
        evidence = observe_mug_height(capture, optics, state.rpy, rim, BENCH)
        assert evidence["estimated_base_above_table_mm"] == pytest.approx(0, abs=2)
        np.testing.assert_allclose(evidence["center_xy_mm"], np.asarray(xy) * 1000, atol=2)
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
        # Physics now runs between reads. Compare both transforms at one encoder
        # sample rather than comparing a stale sample with the moving live body.
        state = body.read()
        optics = projector(state.q, frame)
        snapshot = mj.MjData(m)
        snapshot.qpos[:43] = state.q
        mj.mj_forward(m, snapshot)
        camera_pose = snapshot.cam("head_camera")
        np.testing.assert_allclose(optics.position, camera_pose.xpos - snapshot.body("pelvis").xpos)
        np.testing.assert_allclose(
            optics.rotation, camera_pose.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        )
        wrong = replace(frame, intrinsics=dict(frame.intrinsics, fx=900))
        with pytest.raises(ValueError, match="intrinsics"):
            projector(body.read().q, wrong)
