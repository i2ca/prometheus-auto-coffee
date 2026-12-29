"""Explicit simulator registrations. Configuration never imports user-supplied code."""

from dataclasses import dataclass
from typing import Callable

from coffee_capabilities import COFFEE
from primitives import Capabilities


@dataclass(frozen=True)
class Simulator:
    label: str
    checkpoint_format: str
    capabilities: Capabilities
    open_tasks: Callable


def _mujoco(*args):
    # Listing a manifest must work without initializing a renderer.
    from task_sim import SimTasks

    return SimTasks(*args)


SIMULATORS = {
    "mujoco": Simulator("MuJoCo", "prometheus-mujoco-coffee/1", COFFEE, _mujoco),
}


def simulator(options):
    if options.get("real_robot"):
        raise ValueError("A physical run cannot load a simulator")
    key = options.get("simulator", "mujoco")
    if not isinstance(key, str) or key not in SIMULATORS:
        raise ValueError(f"Unknown simulator {key!r}. Installed: {', '.join(SIMULATORS)}")
    return SIMULATORS[key]
