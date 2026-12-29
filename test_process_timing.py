"""Offline dwell timers, physical evidence and bounded approach geometry."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import sequence_control
from conftest import Clock
from motion_control import Replan
from pickup_primitives import limits as pickup_limits, parse_pickup
from primitives import Command
from robot_limits import resolve_limits, session_limits
from sequence_control import Sequence
from task_machine import TASKS, Blocked


def test_standoff_changes_only_the_penultimate_approach_pose(pickup_reply):
    current = pickup_limits(0.070)
    assert current["lower_beside_mm"] == [-110, -121, 83]
    assert parse_pickup(pickup_reply["commands"], 0.070)
    with session_limits({"motion": {"pickup_side_offset_mm": 48}}):
        previous = pickup_limits(0.070)
        assert previous["lower_beside_mm"] == [-110, -101, 83]
        with pytest.raises(ValueError, match="step 2"):
            parse_pickup(pickup_reply["commands"], 0.070)
    assert previous | {"lower_beside_mm": current["lower_beside_mm"]} == current


@pytest.fixture
def fixture(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(sequence_control, "time", clock)
    sensors = dict(
        seated=True, kettle_upright=True, heating=False, boiled=True, drained=True,
        flow_ml_s=0, switch_mm=0, filter_supported=True, mug_supported=True,
        mug_upright=True, received_ml=0, spilled_ml=0, handle_force_n=0, handle_load=False,
    )
    app = SimpleNamespace(
        guard=Mock(), update=Mock(), event=Mock(), cancelled=SimpleNamespace(wait=clock.sleep),
        bench=SimpleNamespace(contact_kpa=2),
    )
    state = SimpleNamespace(pressure=np.full((9, 12), 101000.0))
    seq = Sequence.__new__(Sequence)
    seq.io = SimpleNamespace(instruments=lambda: sensors.copy())
    seq.waited = set()
    seq.target = np.zeros(43)
    seq.app, seq.baseline = app, state.pressure
    seq.origins = {"kettle_base": np.zeros(3), "grounds": np.zeros(3)}
    seq.measured_wrist = lambda *_: (np.ones(3), np.eye(3))
    return seq, clock, sensors, state


@pytest.mark.parametrize("number, signal, duration", [(4, "boiled", 1.5), (7, "drained", 2.5)])
@pytest.mark.parametrize("diagnostics", [{}, {"temperature_c": 15, "scale_g": 0}])
def test_process_dwell_uses_elapsed_time_instead_of_weight_or_temperature(
    fixture, number, signal, duration, diagnostics
):
    seq, clock, sensors, state = fixture
    seq.task = TASKS[number - 1]
    sensors.update(diagnostics)
    if number == 7:
        sensors["received_ml"] = 120
    with session_limits({"process": {"heat_wait_s": 1.5, "drain_wait_s": 2.5}}):
        assert not seq.condition(number, state)
        start = clock.monotonic()
        seq.maintain(Command("wait_until", "both", signal, (), 3))
        assert duration <= clock.monotonic() - start < duration + 0.11
        assert seq.condition(number, state)
        assert seq.app.guard.call_count > 1
        sensors["seated"] = False
        assert not seq.condition(number, state)


@pytest.mark.parametrize("signal", ["boiled", "drained"])
def test_elapsed_time_cannot_replace_physical_cutoff_or_stop_flow(fixture, signal):
    seq, clock, sensors, _ = fixture
    seq.task = TASKS[3 if signal == "boiled" else 6]
    if signal == "boiled":
        sensors.update(boiled=False, heating=True, temperature_c=100)
    else:
        sensors.update(flow_ml_s=2)
    with session_limits({"process": {"heat_wait_s": 0.2, "drain_wait_s": 0.2}}):
        with pytest.raises(Blocked, match="Timeout"):
            seq.maintain(Command("wait_until", "both", signal, (), 0.4))
    assert not seq.waited


def test_cancellation_interrupts_wait_and_too_short_wait_fails_preflight(fixture):
    seq, _, _, _ = fixture
    seq.task = TASKS[3]
    seq.paths, seq.planner = [], SimpleNamespace(q=seq.target.copy())
    with pytest.raises(Replan, match="at least"):
        seq.preflight([Command("wait_until", "both", "boiled", (), 1)], Event())
    seq.app.guard.side_effect = InterruptedError("Stop")
    with pytest.raises(InterruptedError):
        seq.maintain(Command("wait_until", "both", "boiled", (), 360))
    assert not seq.waited


@pytest.mark.parametrize("seconds", [-1, 0, 361, float("nan")])
def test_invalid_wait_profile(seconds):
    with pytest.raises(ValueError):
        resolve_limits({"process": {"heat_wait_s": seconds}})
