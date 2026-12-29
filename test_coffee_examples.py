"""Offline checks for the numeric demonstrations shared by replay and Astra."""

import json

import pytest

from coffee_examples import examples
from primitives import REGISTRY, Capabilities, parse_batch
from task_machine import KEYS


def test_every_example_round_trips_through_the_command_protocol():
    caps = Capabilities(
        tuple(REGISTRY),
        ("right", "left"),
        ("table", "mug", "grounds", "switch", "lid", "serve"),
        ("boiled", "drained"),
    )
    for task in KEYS:
        batches = examples(task)
        assert batches
        for batch in batches:
            raw = json.loads(json.dumps([c.as_dict() for c in batch], allow_nan=False))
            assert parse_batch(raw, caps) == tuple(batch)


def test_observation_boundaries_and_raised_grasp():
    for task in ("pick_up_mug", "pick_up_coffee"):
        approach, pickup = examples(task)
        assert all(c.op == "pose" for c in approach)
        assert pickup[0].op == "hand"
        assert pickup[-1].op == "hold"
    _, pickup = examples("pick_up_mug")
    assert pickup[1].op == "shift" and pickup[1].args == (0, 0, 82)
    assert all(c.op == "hold" for c in pickup[2:])

    wrap, lift = examples("pick_up_kettle")
    assert wrap[-2].op == "hand" and wrap[-1].op == "hold"
    assert [c.args[2] for c in lift if c.op == "shift"] == [83, 110]
    for task in ("return_kettle", "serve_coffee"):
        lower, release = examples(task)
        assert all(c.op != "hand" for c in lower)
        assert release[0].op == "hand"


def test_pour_keeps_the_spout_path_continuous_and_reversible():
    (batch,) = examples("pour_water")
    reach, tilt, pour, upright = batch[:4]
    assert (tilt.op, pour.op, upright.op) == ("pivot", "hold", "pivot")
    assert (tilt.seconds, pour.seconds, upright.seconds) == (3.3, 4.0, 3.3)
    a, b = tilt.args, upright.args
    start = tuple(a[i] - a[9 + i] for i in range(3))
    assert reach.args == pytest.approx((*start, *a[12:15]))
    assert a[15:] == (0, 0, 65)
    assert b == (*a[6:9], *a[3:6], *a[:3], *a[9:16], 65, 0)
    # The halfway tip stays 14.5 mm to the left of the filter axis.
    assert tuple((a[i] + 2 * a[i + 3] + a[i + 6]) / 4 for i in range(3)) == (3, 14.5, 329)
