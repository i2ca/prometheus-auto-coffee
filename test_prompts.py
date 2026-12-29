"""Exercise prompt editing and rendering without an Astra session."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

import head_vision
import prompt_loader


@pytest.mark.parametrize(
    "name",
    ["plan_motion_primitives", "plan_mug_pickup", "check_grasp_approach", "review_mug_pickup"],
)
def test_observation_is_inserted_once_as_literal_data(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = json.dumps({"goal": "Move $observation_json", "history": ["{pose}", "$width"]})
    prompt = prompt_loader.render_prompt(name, observation_json=data)
    assert prompt.endswith("\n" + data)
    assert prompt.count(data) == 1


@pytest.mark.parametrize("text", ["Missing input", "$typo", "Invalid $"])
def test_bad_template_fails_before_inference(text, tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_loader, "PROMPT_DIR", tmp_path)
    (tmp_path / "experiment.txt").write_text(text)
    with pytest.raises(ValueError, match="experiment.txt"):
        prompt_loader.render_prompt("experiment", observation_json="{}")


def test_landmark_request_archives_only_selected_descriptions(tmp_path, monkeypatch):
    kinds = ["switch", "mug"]
    model = Mock(return_value=dict.fromkeys(kinds))
    monkeypatch.setattr(head_vision, "codex", model)
    head_vision.request(np.zeros((17, 29, 3), np.uint8), kinds, tmp_path, cli="mock")
    prompt = model.call_args.args[2]
    assert (tmp_path / "prompt.txt").read_text() == prompt
    assert "29 x 17" in prompt and "right to 28" in prompt and "down to 16" in prompt
    assert prompt.endswith("\n".join(f"{kind}: {head_vision.LANDMARKS[kind]}" for kind in kinds))
    assert head_vision.LANDMARKS["lid"] not in prompt
