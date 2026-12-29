"""Synthetic observations and a stubbed CLI. No model calls or robot connections."""

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import real_policy
from pickup_primitives import PICKUP_CAPABILITIES, parse_pickup
from primitives import batch_schema, describe


@pytest.fixture
def pickup(tmp_path, monkeypatch, pickup_reply):
    (tmp_path / "head.png").touch()
    q = np.arange(43) * 0.01
    state = SimpleNamespace(q=q, dq=-q * 0.01, rpy=np.zeros(3), reason="private")
    target = dict(
        xyz_m=[0.32, -0.17, 0.07],
        uv=[401, 272],
        confidence=0.99,
        support=0.84,
        private_id="private",
    )
    cli = Mock(return_value=pickup_reply)
    monkeypatch.setattr(real_policy.gpt_cli, "resolve_codex", lambda: "stub")
    monkeypatch.setattr(real_policy.gpt_cli, "codex", cli)
    return tmp_path, state, target, cli


def test_propose_only_the_measured_pickup_primitives(pickup):
    folder, state, target, cli = pickup
    cancelled = Event()
    cli.return_value["commands"][1]["seconds"] = 1.03
    commands = real_policy.request_pickup(
        folder, state, target, diameter_m=0.070, cancelled=cancelled
    )
    assert [c.as_dict() for c in commands] == cli.return_value["commands"]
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
    assert data["primitives"] == describe(PICKUP_CAPABILITIES)
    assert data["pickup_limits"]["diameter_mm"] == 70
    assert json.loads(schema.read_text())["properties"]["commands"] == batch_schema(
        PICKUP_CAPABILITIES
    )
    assert json.loads((folder / "policy-reply.json").read_text()) == cli.return_value


@pytest.mark.parametrize(
    "reply",
    [
        None,
        {},
        {"decision": "stop", "commands": []},
        {"decision": "plan", "commands": []},
        {"decision": "observe_again", "commands": [1]},
        {"decision": "observe_again", "commands": [], "q": [0]},
        {
            "skills": [
                {"action": "reach_mug", "target": "mug"},
                {"action": "lift_mug", "target": "hand"},
            ]
        },
    ],
)
def test_reject_stop_and_invalid_proposals(pickup, reply):
    folder, state, target, cli = pickup
    cli.return_value = reply
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target, diameter_m=0.070)


@pytest.mark.parametrize(
    ("index", "changes"),
    [
        (0, {"seconds": 0.899}),
        (1, {"seconds": 1.081}),
        (2, {"seconds": True}),
        (0, {"args": [-110, -111, 157, 0, 0, 0]}),
        (1, {"frame": "wrist"}),
        (2, {"side": "left"}),
        (2, {"args": [-110, -53, 56, 0, 0, 0]}),
        (2, {"args": [-110, -53, 57, 0, 1, 0]}),
        (3, {"seconds": 1.0}),
        (3, {"args": [0, -0.62, -0.924, 1.001, 0.924, 1.001, 0.924]}),
        (4, {"args": [0, 0, 56]}),
        (4, {"args": [0, 0.01, 55]}),
        (4, {"seconds": 0.89}),
        (5, {"seconds": 1.1}),
        (5, {"force": 1}),
    ],
)
def test_reject_out_of_profile_geometry_timing_and_controls(pickup, index, changes):
    folder, state, target, cli = pickup
    cli.return_value["commands"][index].update(changes)
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target, diameter_m=0.070)


def test_exact_order_and_measured_diameter_required(pickup_reply):
    commands = pickup_reply["commands"]
    for invalid in (commands[:-1], commands[::-1], commands + commands[:1]):
        with pytest.raises(ValueError):
            parse_pickup(invalid, 0.070)
    with pytest.raises(ValueError):
        parse_pickup(commands, 0.080)
    for c in commands[:3]:
        c["args"][1] -= 5
    assert len(parse_pickup(commands, 0.080)) == 6


def test_invalid_sensor_data_and_cancellation(pickup):
    folder, state, target, cli = pickup
    cancelled = Event()
    cancelled.set()
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target, diameter_m=0.070, cancelled=cancelled)
    for bad in (
        dict(target, support=True),
        dict(target, xyz_m=[1, 2]),
        dict(target, uv=[640, 120]),
    ):
        with pytest.raises(ValueError):
            real_policy.request_pickup(folder, state, bad, diameter_m=0.070)
    state.dq[30] = np.nan
    with pytest.raises(ValueError):
        real_policy.request_pickup(folder, state, target, diameter_m=0.070)
    cli.assert_not_called()
