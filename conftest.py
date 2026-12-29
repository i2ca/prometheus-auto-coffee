"""Synthetic model inputs for offline controller tests."""

import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import task_hardware as hw
from robot_signals import Frame


@pytest.fixture(scope="module")
def wide_mug_reply():
    return synthetic_plan()


@pytest.fixture
def pickup_reply():
    return synthetic_plan()


def synthetic_plan():
    """Independent primitive proposal for a 70 mm mug. Never used as a runtime plan."""
    return {
        "decision": "plan",
        "commands": [
            dict(
                op="pose",
                side="right",
                frame="mug",
                seconds=0.9,
                args=[-110, -111, 157, 0, 0, 0, 0, 0.7, 0, 0, 0, 0, 0],
            ),
            dict(op="pose", side="right", frame="mug", seconds=0.9, args=[-110, -101, 83, 0, 0, 0]),
            dict(op="pose", side="right", frame="mug", seconds=0.9, args=[-110, -53, 57, 0, 0, 0]),
            dict(
                op="hand",
                side="right",
                frame="wrist",
                seconds=0.9,
                args=[0, -0.616, -0.924, 1.001, 0.924, 1.001, 0.924],
            ),
            dict(op="shift", side="right", frame="table", seconds=0.9, args=[0, 0, 55]),
            dict(op="hold", side="both", frame="table", seconds=1.0, args=[]),
        ],
    }


class Clock:
    now = 100.0

    def time(self):
        return self.now + 1_700_000_000

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture(params=["real", "sim"])
def observation_robot(monkeypatch, request):
    clock = Clock()
    monkeypatch.setattr(hw, "time", clock)
    state = SimpleNamespace(
        q=np.zeros(43),
        dq=np.zeros(43),
        rpy=np.zeros(3),
        panic=True,
        gpio_ok=False,
        mode="loco",
        thermal_block="",
        fingers_stuck=False,
    )
    camera = SimpleNamespace(
        frames=0,
        stale=False,
        frozen=False,
        optics=dict(
            largura=640,
            altura=360,
            fx=425,
            fy=425,
            cx=319,
            cy=180,
            distorcao=[0] * 5,
            modelo="distortion.inverse_brown_conrady",
        ),
    )

    def telemetry():
        state.hand_time = clock.monotonic() - int(state.fingers_stuck)
        return state

    def latest():
        if not camera.frozen:
            camera.frames += 1
        depth = np.full((360, 640), 720, np.uint16)
        depth[10, 10] += camera.frames
        return Frame(
            rgb=np.full((480, 640, 3), 100, np.uint8),
            timestamp=clock.time() - int(camera.stale),
            received=clock.monotonic(),
            config=dict(
                zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"
            ),
            intrinsics=camera.optics,
            depth_png=base64.b64encode(cv2.imencode(".png", depth)[1]).decode(),
        )

    camera.latest = latest
    # This fake deliberately exposes neither motor methods nor stop channels.
    body = SimpleNamespace(telemetry=telemetry, armed=False, writable=False)
    return SimpleNamespace(
        backend=request.param, label="fixture", camera=camera, body=body, state=state, clock=clock
    )


@pytest.fixture
def initial_arm_fixture(monkeypatch):
    """Place the simulated arms at the start of isolated pickup tests only."""
    import real_motion
    import sim_body

    left = real_motion.INITIAL_LEFT.copy()
    left[5] = real_motion.REST_LEFT[5]
    monkeypatch.setattr(sim_body, "REST_LEFT", left)
    monkeypatch.setattr(sim_body, "REST_RIGHT", real_motion.INITIAL_RIGHT)
