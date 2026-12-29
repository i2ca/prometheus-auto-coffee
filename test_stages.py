"""Offline plan, operator and heater regression tests."""

import argparse
import subprocess
from pathlib import Path

import pytest

from kettle_heater import KettleHeater
from stages import ALL_STAGES, add_options, commands_for, needs_human, selected


def parse(*argv):
    parser = argparse.ArgumentParser()
    add_options(parser)
    return selected(parser, parser.parse_args(argv))


def test_stage_list_runs_without_model_or_episode(tmp_path):
    cli = Path(__file__).with_name("prometheus").resolve()
    result = subprocess.run(
        [cli, "--list-stages", "--no-turn-on-kettle"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = result.stdout.splitlines()
    assert "turn_on_kettle" in rows[3] and "skipped" in rows[3]
    assert "read only" in rows[4] and "wait_for_boil" in rows[4]
    assert "pour_water" in rows[6] and "Human (simulated)" not in result.stdout
    assert "Saving the episode" not in result.stdout


def test_plans():
    assert parse() == ALL_STAGES
    assert parse("--through", "2") == (1, 2)
    assert not needs_human(parse("--stages", "1,2"))
    assert parse("--stages", "3") == (3,)
    assisted = parse("--stages", "1,2,4,5")
    assert assisted == parse("--stages", "1", "2", "4", "5", "--wait-for-human")
    assert needs_human(assisted)
    assert "press_switch" not in commands_for(assisted)
    assert "press_switch" in commands_for(parse())


@pytest.mark.parametrize(
    "args",
    [
        ["--stages", "1,4"],
        ["--stages", "1,2,5"],
        ["--stages", "1,2,2"],
        ["--stages", "1,3,2"],
        ["--stages", "1,2,6"],
        ["--stages", "4,5"],
        ["--stages", "1,,2"],
        ["--wait-for-human"],
        ["--through", "3", "--stages", "1,2"],
    ],
)
def test_invalid_plan_is_rejected(args):
    with pytest.raises(SystemExit):
        parse(*args)


def test_assisted_heating_checks_conditions_and_waits_for_cutoff():
    h = KettleHeater()
    for conditions in [(700, False, True, True), (700, True, False, True), (0, True, True, True)]:
        with pytest.raises(ValueError):
            h.human_start(*conditions)
    h.human_start(700, True, True, True)
    assert h.on and h.temperature_C == h.ambient_C
    for _ in range(2000):
        h.step(0.2, 700, True, True, True)
        if not h.on:
            break
    assert h.last_event == "automatic_boil_cutoff"
    assert h.temperature_C > 99.9 and h.input_energy_J > 0
    assert h.press_seconds == 0
