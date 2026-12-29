"""Synthetic observations and a stubbed CLI. No model calls or robot connections."""

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import real_policy


REACH = {"action": "reach_mug", "target": "mug"}
LIFT = {"action": "lift_mug", "target": "hand"}
STOP = {"action": "stop", "target": "hand"}


@pytest.fixture
def pickup(tmp_path, monkeypatch):
    (tmp_path / "head.png").touch()
    q = np.arange(43) * 0.01
    state = SimpleNamespace(q=q, dq=-q * 0.01, rpy=np.zeros(3), reason="private")
    target = dict(xyz_m=[0.32, -0.17, 0.07], uv=[401, 272], confidence=0.99,
                  support=0.84, private_id="private")
    cli = Mock(return_value={"skills": [REACH, LIFT]})
    monkeypatch.setattr(real_policy.gpt_cli, "resolve_codex", lambda: "stub")
    monkeypatch.setattr(real_policy.gpt_cli, "codex", cli)
    return tmp_path, state, target, cli


def test_propose_only_the_measured_stage_one_skills(pickup):
    folder, state, target, cli = pickup
    cancelled = Event()
    assert real_policy.request_pickup(folder, state, target, cancelled=cancelled) == (
        "reach_mug", "lift_mug"
    )
    cli.assert_called_once()
    _, image, prompt, schema = cli.call_args.args
    assert image == folder / "head.png" and schema == folder / "policy-schema.json"
    assert cli.call_args.kwargs["cancelled"] is cancelled
    data = json.loads((folder / "policy-request.json").read_text())
    assert json.dumps(data) in prompt and "private" not in prompt
    assert data["right_arm"]["q_rad"] == state.q[29:36].tolist()
    assert data["right_dex3"]["dq_rad_s"] == state.dq[36:43].tolist()
    assert data["waist"]["q_rad"] == state.q[12:15].tolist()
    assert data["imu_rpy_rad"] == state.rpy.tolist()
    assert data["mug_rim"]["xyz_m"] == target["xyz_m"]
    assert json.loads((folder / "policy-reply.json").read_text()) == cli.return_value


@pytest.mark.parametrize("reply", [
    None, {}, {"skills": [STOP]}, {"skills": [REACH, STOP]}, {"skills": [LIFT, REACH]},
    {"skills": [REACH]}, {"skills": [REACH, LIFT, LIFT]}, {"skills": [REACH, LIFT], "q": [0]},
    {"skills": [dict(REACH, target="hand"), LIFT]}, {"skills": [REACH, dict(LIFT, height=5)]},
    {"skills": [REACH, dict(LIFT, action="press_switch")]},
])
def test_reject_stop_and_invalid_proposals(pickup, reply):
    folder, state, target, cli = pickup
    cli.return_value = reply
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target)


def test_invalid_sensor_data_and_cancellation(pickup):
    folder, state, target, cli = pickup
    cancelled = Event()
    cancelled.set()
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target, cancelled=cancelled)
    for bad in (dict(target, support=True), dict(target, xyz_m=[1, 2]), dict(target, uv=[640, 120])):
        with pytest.raises(ValueError):
            real_policy.request_pickup(folder, state, bad)
    state.dq[30] = np.nan
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target)
    cli.assert_not_called()
