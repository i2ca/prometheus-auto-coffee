"""Project mock Astra points from a fresh head exposure without network access."""

import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import head_vision
import sim_body
from bench_vision import (
    STAND_HEIGHT_M, SWITCH_TO_BASE_M, TableObservation, locate, observe_table, placement,
)
from mug_depth import level_rim
from real_motion import INITIAL_LEFT, INITIAL_RIGHT, REST_LEFT
from real_projection import D435iCamera
from robot_io import MuJoCoIO
from sim_body import BENCH, DEFAULT_XY, SimBody
from sim_camera import SimCamera, projector


@pytest.mark.parametrize(
    ("kettle", "preboiled", "switch_uv"),
    [((0.455, -0.160), False, (601, 77)), ((0.440, -0.148), True, (595, 85))],
)
def test_metric_origins_from_one_unmodified_head_image(
    monkeypatch, tmp_path, kettle, preboiled, switch_uv
):
    left = INITIAL_LEFT.copy()
    left[5] = REST_LEFT[5]
    monkeypatch.setattr(sim_body, "REST_LEFT", left)
    monkeypatch.setattr(sim_body, "REST_RIGHT", INITIAL_RIGHT)
    # Offset the switch proposal by several pixels. Recover its position
    # from the button's circular top face near the upper image boundary.
    seeds = dict(grounds=(311, 141), switch=(switch_uv[0] - 8, switch_uv[1] + 4))
    calls = []

    def observe(frame, kinds, folder, *, cancelled):
        calls.append(tuple(kinds))
        assert frame.dtype == np.uint8 and frame.shape == (480, 640, 3)
        assert not cancelled.is_set()
        reply = {k: dict(u=u, v=v, visible=True, confidence=95) for k, (u, v) in seeds.items()}
        reply["switch"].update(mount="handle_top", evidence="Raised button on the upper grip")
        return reply

    monkeypatch.setattr(head_vision, "request", observe)
    settings = SimpleNamespace(bench=replace(BENCH, table_z_m=0.01), execute=True, enable_poses=False)
    with SimBody(kettle=kettle, preboiled=preboiled) as body:
        body.connect_bench()
        with SimCamera(body) as camera:
            robot = MuJoCoIO(camera, body, settings)
            measured = {}
            table = observe_table(robot)
            origins = locate(robot, table, tuple(seeds), tmp_path, Event(), report=measured.update)
    assert calls == [tuple(seeds)]
    np.testing.assert_allclose(origins["grounds"], [0.365, 0.025, 0], atol=0.001)
    button = [kettle[0] - 0.0415, kettle[1] - 0.07188, 0]
    np.testing.assert_allclose(origins["switch"], button, atol=0.001)
    np.testing.assert_allclose(origins["switch"] + SWITCH_TO_BASE_M, [*kettle, 0], atol=0.001)
    estimates = json.loads((tmp_path / "estimate.json").read_text())
    assert measured == estimates
    assert table.offset_m == pytest.approx(BENCH.table_z_m, abs=0.001)
    assert estimates["switch"]["plane_z_m"] == pytest.approx(table.offset_m + 0.235)
    np.testing.assert_allclose(estimates["switch"]["uv"], switch_uv, atol=1)
    for kind, seed in seeds.items():
        assert estimates[kind]["raw_uv"] == list(seed)


def test_unused_cancelled_or_unknown_landmarks_do_not_request_images(tmp_path):
    cancelled = Event()
    assert locate(None, None, (), tmp_path, cancelled) == {}
    with pytest.raises(ValueError, match="landmarks"):
        locate(None, None, ("table",), tmp_path, cancelled)
    cancelled.set()
    with pytest.raises(InterruptedError):
        locate(None, None, ("switch",), tmp_path, cancelled)


def test_landmark_and_pickup_projections_agree_on_a_tilted_table():
    camera = D435iCamera(
        np.array([[440., 0, 320], [0, 440, 240], [0, 0, 1]]),
        np.array([0.04, -0.05, 0.48]),
        np.array([[0., -0.8, 0.6], [-1., 0., 0.], [0., -0.6, -0.8]]),
    )
    basis = Rotation.from_rotvec([0.02, -0.03, 0]).as_matrix()
    correction = Rotation.from_rotvec([-0.01, 0.022, 0]).as_matrix()
    up = basis[:, 2]
    offset, height = 0.032, 0.083
    table = TableObservation(None, None, offset, basis, correction)
    surface = dict(up=up, correction=correction, offset_m=offset,
                   distance_m=offset - up @ camera.position)
    pixel = [388, 320]
    rim, _ = level_rim(surface, camera, pixel, height)
    xy = table.aligned(camera).unproject(pixel, offset + height)
    np.testing.assert_allclose(basis @ [*xy, offset + height], rim, atol=1e-10)


@pytest.mark.parametrize("delta_mm", [(0, 0), (2, -16)])
def test_target_and_mug_are_compared_at_the_same_height(delta_mm):
    # Point the target at a known offset from the ordinary rendered mug.
    # Put the reference table 5 mm lower to model the support below it.
    bench = replace(BENCH, table_z_m=BENCH.table_z_m - STAND_HEIGHT_M)
    xy = np.array(DEFAULT_XY) - np.array(delta_mm) / 1000
    seed = dict(raw_xy_m=xy + [0.003, 0.002], plane_z_m=bench.table_z_m + 0.2015)
    with SimBody() as body, SimCamera(body) as sensor:
        frame = sensor.latest()
        camera = projector(body.read().q, frame)
    rgb = frame.rgb.copy()
    p = placement(camera, rgb, bench, xy, seed, supported=True)
    np.testing.assert_array_equal(frame.rgb, rgb)
    np.testing.assert_allclose(p["error_xy_mm"], delta_mm, atol=1.5)
    assert p["centered"] == (delta_mm == (0, 0))
    assert p["filter_uv"] != p["astra_uv"]
    assert p["filter_uv"][1] < p["target_uv"][1] < p["base_uv"][1]
    rim_z = BENCH.table_z_m + BENCH.mug_height_m
    np.testing.assert_allclose(camera.unproject(p["target_uv"], rim_z), xy)
    for image, supported in ((np.zeros_like(rgb), True), (rgb, False)):
        unknown = placement(camera, image, bench, xy, seed, supported=supported)
        assert unknown["reason"] and not unknown["centered"]
        assert unknown["mug_uv"] is None and unknown["error_mm"] is None


@pytest.mark.parametrize("dx, expected", [(0.003, True), (0.0031, False)])
def test_radial_margin_includes_only_mugs_that_fit_on_the_disk(monkeypatch, dx, expected):
    xy = np.array([0.34, -0.014])
    camera = SimpleNamespace(project=lambda points, z: points)
    seed = dict(raw_xy_m=xy, plane_z_m=0.2595)
    monkeypatch.setattr("bench_vision.refine", lambda *args: (xy + [dx, 0.004], 1.0))
    result = placement(camera, None, BENCH, xy, seed, supported=True)
    assert result["centered"] is expected
