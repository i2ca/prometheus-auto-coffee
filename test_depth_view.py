"""Offline checks for the display-only depth view."""

import base64
from dataclasses import replace

import cv2
import numpy as np
import pytest

from depth_view import FAR_MM, NEAR_MM, depth_rgb
from real_projection import D435I_HEIGHT, D435I_PADDING, WIDTH
from robot_limits import session_limits
from robot_signals import Frame


def make_frame(depth):
    ok, png = cv2.imencode(".png", depth)
    assert ok
    rgb = np.full((480, WIDTH, 3), 42, np.uint8)
    rgb.flags.writeable = False
    return Frame(
        rgb,
        1.0,
        1.0,
        config={"cabeca_realsense_como_zed": True},
        depth_png=base64.b64encode(png).decode(),
    )


def test_depth_alignment_fixed_colors_and_original_observation():
    depth = np.zeros((D435I_HEIGHT, WIDTH), np.uint16)
    depth[0, :4] = [NEAR_MM - 10, NEAR_MM, FAR_MM, FAR_MM + 10]
    depth[-1, -1] = 550
    frame = make_frame(depth)
    encoded = frame.depth_png
    view = depth_rgb(frame)
    assert view.dtype == np.uint8 and view.shape == frame.rgb.shape
    assert not view[:D435I_PADDING].any() and not view[-D435I_PADDING:].any()
    near, far = view[D435I_PADDING, [1, 2]]
    assert near[0] > near[2] and far[0] < far[2]
    np.testing.assert_array_equal(view[D435I_PADDING, [0, 3]], [near, far])
    assert not view[D435I_PADDING, 4:].any()
    assert np.all(frame.rgb == 42) and frame.depth_png == encoded

    # An identical distance keeps its color even when other objects move.
    depth.fill(550)
    middle = depth_rgb(make_frame(depth))[D435I_PADDING, 0]
    assert middle.any()
    np.testing.assert_array_equal(view[-D435I_PADDING - 1, -1], middle)


def test_configured_depth_interval_excludes_both_endpoints():
    depth = np.zeros((D435I_HEIGHT, WIDTH), np.uint16)
    depth[40, :5] = [299, 300, 400, 700, 701]
    with session_limits({"depth": {"range_mm": [300, 700]}}):
        row = depth_rgb(make_frame(depth))[D435I_PADDING + 40]
    assert row[2].any() and not row[[0, 1, 3, 4]].any()


def test_missing_malformed_or_empty_depth_is_unavailable():
    frame = make_frame(np.zeros((D435I_HEIGHT, WIDTH), np.uint16))
    for sample in (
        frame,
        replace(frame, config={"zed": True}),
        replace(frame, depth_png=None),
        replace(frame, depth_png="??"),
        make_frame(np.ones((D435I_HEIGHT, WIDTH), np.uint8)),
    ):
        with pytest.raises(ValueError, match="depth"):
            depth_rgb(sample)
