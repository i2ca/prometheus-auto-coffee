"""Offline head-camera tests with mock model estimates on MuJoCo RGB frames."""

import numpy as np
import pytest

import head_vision as hv
from camera import snap
from engine import TABLE, Sim, build, mj

MUG = (0.300, -0.160)


@pytest.fixture(scope="module")
def view():
    sim = Sim(build(cup=MUG))
    sim.wait(0.5)
    with mj.Renderer(sim.m, 720, 960) as renderer:
        frame = snap(renderer, sim.d, "head_camera")
    return frame, hv.Camera.from_mujoco(sim.m, sim.d, frame.shape)


def point(u, v):
    return {"visible": True, "u": u, "v": v, "confidence": 96}


def test_pixel_api(monkeypatch, tmp_path):
    frame = np.zeros((480, 640, 3), np.uint8)
    monkeypatch.setattr(hv, "resolve_codex", lambda: "mock")
    monkeypatch.setattr(hv, "codex", lambda *args: {"mug": point(327, 198)})
    uv, score = hv.locate_gpt(frame, "mug", out=tmp_path)
    np.testing.assert_array_equal(uv, [327, 198])
    assert score == pytest.approx(0.96)


@pytest.mark.parametrize(
    "changes",
    [{"visible": False}, {"u": -1}, {"v": 720}, {"u": True}, {"v": 1.5}, {"confidence": 45}],
)
def test_reject_invalid_observation(changes):
    with pytest.raises(ValueError):
        hv.pixel(np.zeros((720, 960, 3), np.uint8), "mug", {"mug": point(400, 300) | changes})


def test_reject_missing_target():
    with pytest.raises(ValueError):
        hv.pixel(np.zeros((720, 960, 3), np.uint8), "mug", {})


def test_reject_hallucination(view):
    frame, camera = view
    with pytest.raises(ValueError):
        hv.measure(np.zeros_like(frame), "mug", {"mug": point(706, 351)}, camera, TABLE)


@pytest.mark.parametrize(
    "kind,xy,height",
    [
        ("mug", MUG, 0.089),
        ("grounds", (0.340, -0.014), 0.2015),
        ("switch", (0.252, 0.234), 0.027),
        ("lid", (0.335, 0.150), 0.246),
        ("jar", (0.560, -0.310), 0.0755),
    ],
)
def test_recover_center_from_offset_pixel(view, kind, xy, height):
    frame, camera = view
    uv = camera.project(np.array(xy), TABLE + height)
    np.testing.assert_allclose(camera.unproject(uv, TABLE + height), xy, atol=1e-9)
    # The seed is deliberately displaced. The correction must come from visible edges.
    seed = np.rint(uv + [8, -6]).astype(int).tolist()
    observation = point(*seed)
    if kind == "switch":
        observation["mount"] = "base"
    result = hv.measure(frame, kind, {kind: observation}, camera, TABLE)
    np.testing.assert_array_equal(result["raw_uv"], seed)
    tolerance = 0.0025 if kind == "jar" else 0.0015
    assert np.linalg.norm(np.subtract(result["xy_m"], xy)) < tolerance
    assert 0.8 <= result["support"] <= 1.0


def test_policy_uses_head_only(monkeypatch, tmp_path):
    import policy

    sim = Sim(build(cup=MUG))
    sim.wait(0.5)
    monkeypatch.setattr(policy, "resolve_codex", lambda: "mock")
    monkeypatch.setattr(policy, "locate", lambda *_: pytest.fail("overhead fallback"))
    monkeypatch.setattr(policy, "detect", lambda *_: pytest.fail("overhead fallback"))
    calls = []

    def observe(frame, kinds, folder, **kwargs):
        calls.append(kinds)
        camera = hv.Camera.from_mujoco(sim.m, sim.d, frame.shape)
        uv = camera.project(MUG, TABLE + 0.089)
        return {"mug": point(*np.rint(uv).astype(int).tolist())}

    def head_only(renderer, data, camera, flow):
        assert camera == "head_camera"
        return snap(renderer, data, camera, flow)

    monkeypatch.setattr(policy, "request", observe)
    monkeypatch.setattr(policy, "snap", head_only)
    controller = policy.Policy(tmp_path / "decisions", "head")
    with mj.Renderer(sim.m, 720, 960) as renderer:
        action, xy, _ = controller.command(renderer, sim.d, 1, {})
        assert action == "reach_mug"
        np.testing.assert_allclose(xy, MUG, atol=0.001)
        assert controller.command(renderer, sim.d, 1, {}) == ("lift_mug", None, None)
        assert calls == [["mug"]]
        # Reject a missing measurement before advancing to placement.
        with pytest.raises(ValueError, match="grounds"):
            controller.command(renderer, sim.d, 2, {})
        assert controller.history == ["reach_mug", "lift_mug"]
        assert calls[-1] == ["grounds", "mug"]


def test_handle_cannot_stand_in_for_switch_or_archived_base(view):
    frame, camera = view
    reply = {"handle_top": point(480, 170)}
    with pytest.raises(ValueError, match="switch"):
        hv.locate_gpt(frame, "switch", reply=reply)
    reply["switch"] = point(475, 171) | {"mount": "handle_top"}
    assert hv.locate_gpt(frame, "switch", reply=reply)[0].tolist() == [475, 171]
    with pytest.raises(ValueError, match="base switch"):
        hv.measure(frame, "switch", reply, camera, TABLE)
    with pytest.raises(ValueError, match="no calibrated rim"):
        hv.measure(frame, "handle_top", reply, camera, TABLE)


@pytest.mark.parametrize("mount", ["base", "other", "unknown", None])
def test_upper_handle_calibration_rejects_other_switch_mounts(mount):
    frame = np.zeros((480, 640, 3), np.uint8)
    reply = {"switch": point(601, 77) | {"mount": mount}}
    with pytest.raises(ValueError, match="switch"):
        hv.measure(frame, "switch", reply, None, TABLE, switch_mount="handle_top")


@pytest.mark.parametrize("temporary", [False, True])
def test_cancel_localization_without_an_image_upload(tmp_path, monkeypatch, temporary):
    from threading import Event

    frame = np.zeros((480, 640, 3), np.uint8)
    stop = Event()
    calls = []

    def request(*args, cancelled):
        calls.append(cancelled)
        assert cancelled is stop
        cancelled.set()
        raise RuntimeError("Localization cancelled")

    monkeypatch.setattr(hv, "resolve_codex", lambda: "offline")
    monkeypatch.setattr(hv, "codex", request)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cancelled"):
            hv.locate_gpt(frame, "mug", out=None if temporary else tmp_path, cancelled=stop)
    assert calls == [stop]
