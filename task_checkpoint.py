"""Versioned, simulation-only state at a completed coffee task boundary."""

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from engine import mj
from handle import Grip

_FORMAT = "prometheus-mujoco-coffee/1"
_STATE = mj.mjtState.mjSTATE_INTEGRATION
_COUNTERS = (
    "peak_stroke",
    "peak_force",
    "max_tilt",
    "seconds_on_target",
    "max_tip_error",
    "activated",
    "boiled",
    "human_started",
    "cup_held",
    "jar_held",
    "seated",
    "max_penetration",
    "peak_overlap",
)


def _model_id(sim):
    """Identify the compiled layout and dynamics without hashing textures or mutable LEDs."""
    m = sim.m
    digest = hashlib.sha256(mj.__version__.encode())
    digest.update(m.names)
    for array in (
        [m.opt.timestep],
        m.opt.gravity,
        m.qpos0,
        m.body_pos,
        m.body_quat,
        m.body_mass,
        m.body_inertia,
        m.jnt_range,
        m.geom_pos,
        m.geom_quat,
        m.geom_size,
        m.geom_friction,
        m.geom_solref,
        m.dof_damping,
        m.dof_frictionloss,
        sim.kp,
        sim.kd,
    ):
        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def _plain(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Unsupported checkpoint value {type(value).__name__}")


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, default=_plain).encode()


def _vector(value, size):
    if (
        not isinstance(value, list)
        or len(value) != size
        or not all(type(n) in (int, float) and math.isfinite(n) for n in value)
    ):
        raise ValueError(f"Expected a finite vector of length {size}")
    return np.array(value, dtype=np.float64)


def _metadata(task, landmarks):
    if not isinstance(task, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", task):
        raise ValueError("Missing completed task name")
    if not isinstance(landmarks, dict):
        raise ValueError("Expected camera landmarks")
    for xy in landmarks.values():
        _vector(xy, 2)


def save_checkpoint(path, sim, bench, task, scene, landmarks):
    """Publish a complete JSON snapshot atomically without advancing the simulation."""
    if bench.sim is not sim or bench.prohibited:
        raise ValueError("Cannot checkpoint a mismatched or failed coffee simulation")
    state = np.empty(mj.mj_stateSize(sim.m, _STATE))
    mj.mj_getState(sim.m, sim.d, state, _STATE)
    data = {
        "format": _FORMAT,
        "model": _model_id(sim),
        "task": task,
        "scene": scene,
        "landmarks": landmarks,
        "integration": state,
        # Sim.step uses the previous dynamics pass for gravity compensation.
        # Recomputing this at the newly integrated position changes the first torque.
        "bias": sim.d.qfrc_bias,
        "target": sim.q,
        "steps": sim.steps,
        "action": sim.action,
        "button_rgba": sim.m.geom_rgba[bench.button],
        "counters": {key: getattr(bench, key) for key in _COUNTERS},
        "grip": asdict(bench.grip),
        "contacts": sorted(bench.contacts),
        "heater": asdict(bench.heat),
        "water": asdict(bench.water),
        "flow": bench.flow,
    }
    data = json.loads(_canonical(data))
    _metadata(data["task"], data["landmarks"])
    data["sha256"] = hashlib.sha256(_canonical(data)).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(data, out, allow_nan=False, indent=2)
            out.write("\n")
            out.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _fields(values, reference):
    """Only copy the scalar fields defined by the receiving simulator."""
    if not isinstance(values, dict) or values.keys() != reference.keys():
        raise ValueError("Unexpected checkpoint fields")
    for key, example in reference.items():
        value = values[key]
        if isinstance(example, (float, np.floating)):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Expected a finite number for {key}")
        elif type(value) is not type(example):
            raise ValueError(f"Invalid type for {key}")
    return values


def restore_checkpoint(path, sim, bench, scene):
    """Restore a compatible simulator in place. Never replay a motor command."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise ValueError("Expected a versioned MuJoCo checkpoint")
        if data.pop("sha256") != hashlib.sha256(_canonical(data)).hexdigest():
            raise ValueError("Checkpoint checksum mismatch")
        if (
            bench.sim is not sim
            or data["model"] != _model_id(sim)
            or data["scene"] != json.loads(_canonical(scene))
        ):
            raise ValueError("Checkpoint does not match the configured simulation scene")
        _metadata(data["task"], data["landmarks"])
        state = _vector(data["integration"], mj.mj_stateSize(sim.m, _STATE))
        bias = _vector(data["bias"], sim.m.nv)
        target = _vector(data["target"], len(sim.q))
        color = _vector(data["button_rgba"], 4)
        steps = data["steps"]
        if (
            type(steps) is not int
            or steps < 0
            or not math.isclose(steps * sim.m.opt.timestep, state[0], abs_tol=1e-9)
        ):
            raise ValueError("Inconsistent simulation time")
        if not isinstance(data["action"], str) or not isinstance(data["flow"], dict):
            raise ValueError("Invalid simulation action or flow")
        counters = _fields(data["counters"], {key: getattr(bench, key) for key in _COUNTERS})
        heater = _fields(data["heater"], asdict(bench.heat))
        water = _fields(data["water"], asdict(bench.water))
        grip = Grip(**_fields(data["grip"], asdict(bench.grip)))
        contacts = {(a, b) for a, b in data["contacts"]}
        if any(name not in bench.names for pair in contacts for name in pair):
            raise ValueError("Unknown body in contact data")
    except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
        raise ValueError(f"Invalid simulation checkpoint {path}: {exc}") from exc

    mj.mj_setState(sim.m, sim.d, state, _STATE)
    mj.mj_forward(sim.m, sim.d)
    sim.d.qfrc_bias[:] = bias
    sim.q[:] = target
    sim.steps, sim.action = steps, data["action"]
    sim.m.geom_rgba[bench.button] = color
    bench.contacts, bench.grip, bench.flow = contacts, grip, data["flow"]
    bench.prohibited.clear()
    for obj, fields in ((bench, counters), (bench.heat, heater), (bench.water, water)):
        for key, value in fields.items():
            setattr(obj, key, value)
    return data["task"], data["landmarks"]
