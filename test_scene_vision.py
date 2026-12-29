"""Offline tests for visual inventory, independent of the robot and its planner."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import scene_vision as scene

FRAME = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
MUG = {"label": "mug", "u": 0, "v": 7, "confidence": 100}


@pytest.fixture
def model(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(scene, "resolve_codex", lambda: "mock-cli")
    monkeypatch.setattr(scene, "codex", mock)
    return mock


def test_inspect_scene(model, tmp_path):
    objects = [MUG, MUG | {"u": 11, "v": 0}, MUG | {"label": "robot hand", "u": 6}]
    model.return_value = {"objects": objects}
    out = tmp_path / "inventory"
    assert scene.inspect_scene(FRAME, out) == objects
    prompt = (out / "prompt.txt").read_text()
    assert "12 x 8" in prompt and "top rim" in prompt
    model.assert_called_once_with("mock-cli", out / "head.png", prompt, out / "schema.json")
    with Image.open(out / "head.png") as image:
        np.testing.assert_array_equal(image, FRAME)
    assert json.loads((out / "reply.json").read_text()) == model.return_value
    schema = json.loads((out / "schema.json").read_text())
    assert set(schema["properties"]["objects"]["items"]["required"]) == MUG.keys()


def test_empty_scene(model, tmp_path):
    model.return_value = {"objects": []}
    assert scene.inspect_scene(FRAME, tmp_path) == []


@pytest.mark.parametrize("bad", [None, FRAME[:, :, 0], FRAME[:0], FRAME.astype(float)])
def test_invalid_input_never_calls_model(model, tmp_path, bad):
    with pytest.raises(ValueError, match="RGB"):
        scene.inspect_scene(bad, tmp_path)
    model.assert_not_called()


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [MUG],
        {"objects": MUG},
        {"objects": [], "unexpected": []},
        {"objects": [None]},
        {"objects": [MUG, MUG]},
        {"objects": [MUG | {"extra": 1}]},
        {"objects": [{"label": "mug"}]},
    ],
)
def test_reject_malformed_reply(model, tmp_path, reply):
    model.return_value = reply
    with pytest.raises(ValueError):
        scene.inspect_scene(FRAME, tmp_path)
    assert json.loads((tmp_path / "reply.json").read_text()) == reply


@pytest.mark.parametrize(
    "changes",
    [
        {"label": None},
        {"label": " "},
        {"label": "a" * 65},
        {"label": "<img>"},
        {"u": True},
        {"u": -1},
        {"u": 12},
        {"v": 0.5},
        {"v": -1},
        {"v": 8},
        {"confidence": False},
        {"confidence": -1},
        {"confidence": 101},
    ],
)
def test_reject_invalid_item(model, tmp_path, changes):
    model.return_value = {"objects": [MUG, MUG | changes]}
    with pytest.raises(ValueError):
        scene.inspect_scene(FRAME, tmp_path)
