"""Independent arm fixture. No coffee skills, simulator or robot connection."""

import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import gpt_cli
from motion_control import execute
from primitives import Capabilities, Command, describe, parse_batch
from task_machine import Blocked
from task_policy import run_goal

CAPS = Capabilities(("pose", "shift", "hand", "hold"), ("right",), ("bench",))
GOAL = SimpleNamespace(
    id="line_up",
    title="Align a tool",
    requirement="Tool in hand",
    result="Move to the inspection mark 25 mm to the left.",
)
SHIFT = Command("shift", "right", "table", (0, 25, 0), 0.6).as_dict()


class Fixture:
    capabilities = CAPS

    def __init__(self):
        self.p = np.zeros(3)
        self.motion = []
        self.images = 0

    def wrist(self, side):
        return self.p, np.eye(3)

    def origin(self, frame):
        return np.array([0.11, 0, 0.2])

    def move(self, command, target):
        self.motion.append(command)
        self.p = target.position

    def maintain(self, cmd):
        self.motion.append(cmd)

    def observe(self):
        self.images += 1
        return np.full((5, 5, 3), self.images, dtype=np.uint8), {
            "wrist_mm": (self.p * 1000).tolist()
        }

    def verified(self):
        return np.allclose(self.p, [0, 0.025, 0])


@pytest.mark.parametrize(
    "changes",
    [
        {"op": "lift_mug"},
        {"op": "stop"},
        {"side": "left"},
        {"frame": "bench"},
        {"seconds": True},
        {"seconds": 0.09},
        {"seconds": 10.01},
        {"seconds": float("nan")},
        {"args": [0, float("inf"), 0]},
        {"args": [False, 0, 0]},
        {"args": [0, 1]},
        {"args": [0, 0, 301]},
        {"args": [0, 10**500, 0]},
        {"torques": [1]},
        {"op": "hand", "args": [0] * 6 + [4], "frame": "wrist"},
    ],
)
def test_invalid_tail_rejects_every_command(changes):
    port = Fixture()
    with pytest.raises(ValueError):
        execute(port, [SHIFT, SHIFT | changes], Event())
    assert not port.motion


def test_manifest_is_monotone_and_batches_are_bounded():
    subset = CAPS.restrict(["hold", "pivot"])
    assert set(describe(subset)["operations"]) == {"hold"}
    for values in ([], [SHIFT] * 11):
        with pytest.raises(ValueError):
            parse_batch(values, CAPS)
    with pytest.raises(ValueError):
        parse_batch([SHIFT], subset)
    with pytest.raises(ValueError):
        CAPS.restrict(["unknown"])


def reply(action, *commands):
    return dict(action=action, evidence="Measured tool position.", commands=list(commands))


def run(tmp_path, monkeypatch, port, replies, *, budget=8, cancel=None):
    model = Mock(side_effect=replies)
    monkeypatch.setattr(gpt_cli, "resolve_codex", lambda: "stub")
    monkeypatch.setattr(gpt_cli, "codex", model)
    run_goal(GOAL, port, tmp_path, cancel or Event(), policy="astra", max_decisions=budget)
    return model


def test_new_goal_without_demonstrations_reobserves_and_corrects(tmp_path, monkeypatch):
    port = Fixture()
    model = run(
        tmp_path,
        monkeypatch,
        port,
        [
            reply("act", SHIFT | {"args": [0, 30, 0]}),
            reply("observe"),
            reply("act", SHIFT | {"args": [0, -5, 0]}),
            reply("finish"),
        ],
    )
    assert port.verified() and len(port.motion) == 2
    assert model.call_count == port.images == 4
    evidence = [
        json.loads(path.read_text()) for path in sorted(tmp_path.glob("*/observation.json"))
    ]
    assert [r["measured"]["wrist_mm"][1] for r in evidence] == pytest.approx([0, 30, 30, 25])
    assert evidence[-1]["verified"] and not evidence[-1]["example_batches"]
    assert len(evidence[-1]["prior_decisions"]) == 3
    assert "pivot" not in evidence[0]["capabilities"]["operations"]


@pytest.mark.parametrize(
    "replies",
    [
        [reply("finish")],
        [reply("stop")],
        [reply("observe", SHIFT)],
        [reply("act")],
        [reply("observe")] * 2,
        [reply("observe"), reply("act", SHIFT)],
        [reply("act", SHIFT, SHIFT | {"side": "left"})],
    ],
)
def test_decision_boundaries_cannot_bypass_verification(tmp_path, monkeypatch, replies):
    port = Fixture()
    with pytest.raises(Blocked):
        run(tmp_path, monkeypatch, port, replies, budget=2)
    assert not port.motion


def test_model_reply_after_cancellation_never_moves(tmp_path, monkeypatch):
    port = Fixture()
    cancel = Event()

    def respond(*args, **kwargs):
        cancel.set()
        return reply("act", SHIFT)

    with pytest.raises(InterruptedError):
        run(tmp_path, monkeypatch, port, respond, cancel=cancel)
    assert not port.motion


def test_unit_conversion_and_frame_convention():
    port = Fixture()
    pose = Command("pose", "right", "bench", (35, 0, -11, 0, 0, 90), 0.5)
    port.move = Mock()
    execute(port, [pose.as_dict()], Event())
    target = port.move.call_args.args[1]
    np.testing.assert_allclose(target.position, [0.145, 0, 0.189])
    np.testing.assert_allclose(target.rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)


def test_only_rejected_preflight_can_be_replanned(tmp_path, monkeypatch):
    from motion_control import Replan

    port = Fixture()
    port.preflight = Mock(side_effect=[Replan("Out of reach"), None])
    run(
        tmp_path,
        monkeypatch,
        port,
        [reply("act", SHIFT | {"args": [0, 200, 0]}), reply("act", SHIFT), reply("finish")],
    )
    assert port.verified() and len(port.motion) == 1
    feedback = json.loads((tmp_path / "02/observation.json").read_text())
    assert feedback["prior_decisions"][0]["rejected_before_motion"] == "Out of reach"
    assert feedback["measured"]["wrist_mm"] == [0, 0, 0]


def test_no_retry_after_live_motion_failure(tmp_path, monkeypatch):
    port = Fixture()
    port.move = Mock(side_effect=RuntimeError("contact lost"))
    with pytest.raises(RuntimeError, match="contact lost"):
        run(tmp_path, monkeypatch, port, [reply("act", SHIFT), reply("act", SHIFT)])
    port.move.assert_called_once()
    assert port.images == 1


def test_pose_cannot_bypass_disabled_hand():
    caps = CAPS.restrict(["pose"])
    args = [0, 0, 0, 0, 0, 0] + [0] * 7
    assert describe(caps)["operations"]["pose"]["argument_counts"] == [6]
    with pytest.raises(ValueError):
        parse_batch([Command("pose", "right", "bench", tuple(args), 1).as_dict()], caps)
