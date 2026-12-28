"""Exercise the WLA camera wire format offline, without opening any TCP ports."""

import base64
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest
import zmq

import real_camera
from real_camera import CameraError, RealCamera, decode_frame

HEAD = "head_stereo_left"
CONFIG = {"zed": True, "zed_modo": "vga", "zed_enquadramento": "largo"}


def packet(stamp=1000.0, key=HEAD, shape=(480, 640, 3)):
    # Like cameras_wla_server.py, the sender passes an RGB buffer to imencode.
    rgb = np.full(shape, (239, 116, 15), dtype=np.uint8)
    image = base64.b64encode(cv2.imencode(".jpg", rgb)[1]).decode()
    return json.dumps(
        {
            "images": {key: image, "head_d435_depth": {"part": 1, "encoding": "png"}},
            "timestamps": {key: stamp},
            "servidor": {"config": CONFIG},
        }
    ).encode()


def test_camera_rgb_and_config():
    frame = decode_frame(packet())
    assert frame.config == CONFIG and frame.timestamp == 1000 and frame.key == HEAD
    assert (
        decode_frame(packet(key="head_stereo_right"), "head_stereo_right").key
        == "head_stereo_right"
    )
    assert frame.rgb.shape == (480, 640, 3) and not frame.rgb.flags.writeable
    np.testing.assert_allclose(frame.rgb[0, 0], [239, 116, 15], atol=2)


@pytest.mark.parametrize("stamp", [None, True, 0, -1, float("nan"), float("inf"), "123"])
def test_bad_camera_timestamp(stamp):
    with pytest.raises(CameraError):
        decode_frame(packet(stamp))


def test_camera_rejects_corruption_wrong_key_and_size():
    for bad in (b"{}", b"bad", packet(key="wrist_left"), packet(shape=(360, 640, 3))):
        with pytest.raises(CameraError):
            decode_frame(bad)
    msg = json.loads(packet())
    for image in ("@#$", "YWJj", None):
        msg["images"][HEAD] = image
        with pytest.raises(CameraError):
            decode_frame(json.dumps(msg).encode())


def test_repeat_does_not_renew_age_and_errors_invalidate_immediately(monkeypatch):
    now = SimpleNamespace(unix=1000.0, mono=12.0)
    monkeypatch.setattr(
        real_camera, "time", SimpleNamespace(time=lambda: now.unix, monotonic=lambda: now.mono)
    )
    camera = RealCamera("unused")
    camera._update(packet(999.0))
    with pytest.raises(CameraError, match="Stale"):
        camera.latest()
    camera._update(packet(1001.0))
    with pytest.raises(CameraError, match="future"):
        camera.latest()
    camera._update(packet())
    assert camera.latest().received == 12.0
    now.mono += 0.8
    camera._update(packet())
    assert camera.status()["age_ms"] == 800
    with pytest.raises(CameraError, match="Stale"):
        camera.latest()
    now.unix += 0.8
    camera._update(packet(1000.8))
    assert camera.status()["ok"]
    camera._update(packet(1000.7))
    with pytest.raises(CameraError, match="Out-of-order"):
        camera.latest()
    camera._update(packet(1000.81))
    camera._update(packet(key="wrist_right"))
    with pytest.raises(CameraError, match="Missing"):
        camera.latest()


def test_subscriber_and_shutdown():
    endpoint = f"inproc://{uuid4()}"
    camera = RealCamera("unused")
    camera.endpoint = endpoint
    with pytest.raises(CameraError, match="Waiting"):
        camera.wait(timeout=0)
    with zmq.Context.instance().socket(zmq.XPUB) as publisher:
        publisher.bind(endpoint)
        with camera:
            assert publisher.poll(2000, zmq.POLLIN)
            assert publisher.recv() == b"\x01"  # empty-topic SUB request
            stamp = time.time()
            publisher.send_multipart([packet(stamp), b"unused depth part"])
            assert camera.wait(timeout=2.0).timestamp == stamp
    assert not camera._thread.is_alive()
    with pytest.raises(CameraError, match="closed"):
        camera.latest()
