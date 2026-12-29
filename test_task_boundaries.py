"""A short planner batch may release an object before it withdraws the hand."""

import json
from pathlib import Path
from threading import Event

import pytest

from archive.full_scene import SimTasks
from cli_config import DEFAULTS
from coffee_examples import examples
from coffee_motion import CoffeeMotion
from motion_control import execute
from task_machine import TASKS

CHECKPOINTS = Path(__file__).parent / "demo" / "workflow" / "checkpoints"


@pytest.mark.parametrize(
    ("number", "split"),
    [
        (2, 5),  # Mug seated under the filter, fingers open.
        (3, 4),  # Heater on, switch still pressed.
        (7, 10),  # Kettle seated and released, hand still beside the handle.
        (9, 3),  # Mug on the table, fingers open.
    ],
)
def test_completion_requires_withdrawal(number, split, tmp_path):
    task = TASKS[number - 1]
    prior = CHECKPOINTS / f"{number - 1:02d}-{task.predecessor}.json"
    options = DEFAULTS | {"resume": prior, "policy": "local", "open-browser": False}
    session = SimTasks(options, tmp_path, Event(), lambda *args: None)
    # Replay the reference visual estimates without opening a renderer or running a model.
    reference = CHECKPOINTS / f"{number:02d}-{task.id}.json"
    session.landmarks.update(json.loads(reference.read_text())["landmarks"])
    session.check(task, before=True)
    motion = CoffeeMotion(session, task)
    commands = [cmd.as_dict() for batch in examples(task.id) for cmd in batch]
    execute(motion, commands[:split], session.cancelled)
    bench = session.bench
    if number == 2:
        session.sim.wait(0.3)  # Let the unloaded mug pass the stand's stability check.
        assert bench.passed(2)
    elif number == 3:
        assert bench.heat.on and bench.fingers("left", "chave") and bench.stroke[0] > 0.0028
    elif number == 7:
        assert bench.has("chaleira", "base_eletrica") and not bench.grip.wrapped
        assert bench.water.filter_ml < 0.05
    else:
        assert bench.has("copo", "mesa") and not bench.fingers("right", "copo")
    assert not motion.verified()
    execute(motion, commands[split:], session.cancelled)
    assert motion.verified()
