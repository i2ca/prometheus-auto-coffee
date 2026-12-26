"""Ensure removing the switch skill also removes its visual and model dependencies."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import policy

ASSISTED = (1, 2, 4, 5)


@pytest.mark.parametrize("mode", ("local", "gpt", "head"))
def test_human_switch_needs_no_robot_decision(tmp_path, monkeypatch, mode):
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    points = {"mug": [22, 10], "grounds": [16, 6], "lid": [5, 8]}
    expected = [name for name in policy.ACTIONS if name != "press_switch"]
    requests = []

    def response(cli, image, prompt, schema):
        props = json.loads(schema.read_text())["properties"]
        assert props["action"]["enum"] == [*expected, "stop"]
        assert props["target"]["enum"] == ["A", "B", "C", "hand"]
        assert "press_switch" not in prompt
        assert "Letters A, B and C" in prompt
        action = expected[len(requests)]
        requests.append(action)
        if policy.ACTIONS[action][0] >= 4:
            assert "heating is complete" in prompt
        label = {None: "hand", "mug": "C", "grounds": "B", "lid": "A"}[policy.ACTIONS[action][1]]
        return dict(action=action, target=label)

    def observe(rgb, kinds, *args, **kwargs):
        requests.append(kinds)
        return {}

    monkeypatch.setattr(policy, "resolve_codex", lambda: "mock")
    monkeypatch.setattr(policy, "codex", response)
    monkeypatch.setattr(policy, "request", observe)
    monkeypatch.setattr(policy.Camera, "from_mujoco", lambda *_: None)
    monkeypatch.setattr(policy, "measure", lambda rgb, name, *args: {"xy_m": points[name]})
    monkeypatch.setattr(policy, "panel", lambda *_: Image.fromarray(frame))
    monkeypatch.setattr(policy, "snap", lambda *_: frame)
    monkeypatch.setattr(policy, "locate", lambda rgb, kind: (np.array(points[kind]), 1))
    monkeypatch.setattr(policy, "detect", lambda rgb, kind: points[kind])
    controller = policy.Policy(tmp_path / "decisions", mode, stages=ASSISTED)
    state = SimpleNamespace(time=0, model=None)

    for cmd in expected:
        stage = policy.ACTIONS[cmd][0]
        assert controller.command(None, state, stage, {})[0] == cmd
    assert controller.history == expected
    if mode == "head":
        assert requests == [["mug"], ["grounds", "mug"], ["lid"], ["grounds"]]
    elif mode == "gpt":
        assert requests == expected
    else:
        assert not requests
