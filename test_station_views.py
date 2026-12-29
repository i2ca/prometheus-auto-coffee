"""Operator view selection over authenticated HTTP without opening any sockets."""

import base64
import io
import json
import time
from dataclasses import replace
from email.message import Message
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import station
from real_camera import RealCamera
from robot_signals import CameraError
from station import Handler


@pytest.fixture
def console(monkeypatch):
    monkeypatch.setattr(station, "time", SimpleNamespace(sleep=lambda _: None))
    camera = RealCamera("unused")
    assert not camera.status()["has_depth"]
    stamp = time.time()
    color = np.full((480, 640, 3), (175, 90, 10), np.uint8)
    depth = np.full((360, 640), 500, np.uint16)

    def encode(ext, image):
        ok, data = cv2.imencode(ext, image)
        assert ok
        return base64.b64encode(data).decode()

    camera._update(
        json.dumps(
            {
                "timestamps": {camera.key: stamp, "head_d435_depth": stamp},
                "images": {
                    camera.key: encode(".jpg", color),
                    "head_d435_depth": encode(".png", depth),
                },
                "servidor": {"config": {"cabeca_realsense_como_zed": True}},
            }
        )
    )
    return SimpleNamespace(
        camera=camera,
        snapshot=lambda: {"camera": camera.status()},
        reference_frame=camera.latest(),
    )


def request(console, path, *, authorized=True):
    reply = Mock()
    Handler.do_GET(
        SimpleNamespace(
            path="/api/" + path,
            server=SimpleNamespace(station=console),
            authorized=lambda: authorized,
            reply=reply,
        )
    )
    reply.assert_called_once()
    return reply.call_args


def image(console, path, expected):
    args, headers = request(console, path)
    assert args[0] == 200 and args[2] == "image/jpeg" and headers["view"] == expected
    return cv2.imdecode(np.frombuffer(args[1], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


@pytest.mark.parametrize("payload", [{"height_confirmed": True}, {}, {"measured_mm": 58}])
def test_init_accepts_only_the_challenge(payload):
    command, reply = Mock(), Mock()
    content = json.dumps(dict(payload, challenge="once")).encode()
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(content))
    Handler.do_POST(SimpleNamespace(
        path="/api/init-tasks", authorized=lambda: True, headers=headers,
        rfile=io.BytesIO(content), server=SimpleNamespace(station=SimpleNamespace(command=command)),
        reply=reply,
    ))
    if payload:
        command.assert_not_called()
        assert reply.call_args.args[0] == 409
    else:
        command.assert_called_once_with("/api/init-tasks", "once")
        assert reply.call_args.args[0] == 200


def test_real_camera_exposes_only_paired_head_views(console):
    status = request(console, "state").args[1]["camera"]
    assert status["views"] == ["rgb", "depth"]
    assert request(console, "front.jpg").args[0] == 404
    original = console.camera.latest()
    rgb = image(console, "frame.jpg", "rgb")
    depth = image(console, "depth.jpg", "depth")
    assert depth.shape == rgb.shape == (480, 640, 3)
    # JPEG chroma subsampling can bleed into the block next to the active area.
    assert not depth[:40].any() and not np.array_equal(depth[240], rgb[240])
    assert console.camera.latest() is original
    np.testing.assert_array_equal(image(console, "reference.jpg", "rgb"), rgb)


def test_missing_or_malformed_depth_preserves_live_color(console):
    rgb = image(console, "frame.jpg", "rgb")
    console.camera._frame = replace(console.reference_frame, depth_png=None)
    assert request(console, "state").args[1]["camera"]["views"] == ["rgb"]
    for depth in (None, "invalid"):
        console.camera._frame = replace(console.reference_frame, depth_png=depth)
        np.testing.assert_array_equal(image(console, "depth.jpg", "rgb"), rgb)


def test_spectator_view_never_substitutes_for_stale_head_video(console):
    front = np.full((480, 640, 3), 130, dtype=np.uint8)
    console.camera.front_rgb = Mock(return_value=front)
    assert request(console, "state").args[1]["camera"]["views"] == ["rgb", "depth", "front"]
    np.testing.assert_array_equal(image(console, "front.jpg", "front"), front)
    console.camera.front_rgb.side_effect = CameraError("Observer unavailable")
    rgb = image(console, "frame.jpg", "rgb")
    np.testing.assert_array_equal(image(console, "front.jpg", "rgb"), rgb)
    console.camera.close()
    for path in ("frame.jpg", "depth.jpg", "front.jpg"):
        assert request(console, path).args[0] == 503
    assert console.camera.front_rgb.call_count == 2


@pytest.mark.parametrize("path", ["frame.jpg", "depth.jpg", "front.jpg", "reference.jpg"])
def test_all_views_require_session_token(path):
    assert request(None, path, authorized=False).args[0] == 403
