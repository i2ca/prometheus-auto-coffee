"""Typed Prometheus profiles. No robot, model, graphics or network imports."""

import argparse
import math
from pathlib import Path

import yaml

from primitives import REGISTRY
from robot_limits import RobotLimits, as_profile, resolve_limits
from simulators import simulator
from task_machine import KEYS, task_id

DEFAULT_FILE = Path(__file__).with_name("config.yaml")
GLOBAL = {
    "real_robot": False,
    "simulator": "mujoco",
    "execute": False,
    "list-primitives": False,
    "primitives": None,
    "video": False,
    "open-browser": True,
    "port": 0,
    "robot-host": None,
    "calibration": None,
    "bench": None,
    "enable-poses": False,
    "list-stages": False,
    "start-at": None,
    "resume": None,
}
PAIRS = ("cup", "filter-xy", "kettle")
SCENE = dict.fromkeys(PAIRS) | {"preboiled-kettle": False}
SECTIONS = {
    "tasks": dict.fromkeys(KEYS, True),
    "scene": SCENE,
    "isaacsim": {
        "isaac-python": ".cache/isaac-env/bin/python",
        "robot-usd": ".cache/isaac-assets/assets/robots/g1-29dof-dex3-base-fix-usd/g1_29dof_with_dex3_base_fix.usd",
        "objects-dir": "../UnifoLM-WLA-Prometheus/lw_cafe/objetos_usd",
        "physics-hz": 250,
        "camera-fps": 15,
        "front-camera": True,
        "startup-timeout-s": 300,
    },
    "supervision": {"guide": False, "review": False, "level-table": True},
    "locate": {"image": None, "only": None},
    "watch": {"stage": 0, "verify": False},
    "verify": {"folder": "demo"},
    "configure": {"zed": None, "read-d435i": False, "d435i-urdf": None, "replace": False},
    "dex3": {"guided": False},
}
DEFAULTS = GLOBAL | SECTIONS | {"limits": as_profile(RobotLimits())}


class ProfileLoader(yaml.SafeLoader):
    """Detect ambiguous keys instead of silently taking the last occurrence."""

    def construct_scalar(self, node):
        # PyYAML also treats yes/on as true. Require an unambiguous spelling
        # before a file can enable a device, overwrite a profile or send a photo.
        if node.tag == "tag:yaml.org,2002:bool" and node.value.lower() not in ("true", "false"):
            raise ValueError(f"Line {node.start_mark.line + 1}: use true or false for switches")
        return super().construct_scalar(node)

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError(
                    f"Line {key_node.start_mark.line + 1}: invalid or duplicate key {key!r}"
                )
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def checked(key, value, default):
    if value is None and default is None:
        return None
    if isinstance(default, bool):
        if type(value) is not bool:
            raise ValueError("expected true or false")
    elif key == "start-at":
        return task_id(value)
    elif key in PAIRS:
        if not (
            isinstance(value, list)
            and len(value) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in value)
        ):
            raise ValueError("expected a finite [X, Y] pair in meters")
    elif key in ("stage", "port"):
        high = 5 if key == "stage" else 65535
        if type(value) is not int or not 0 <= value <= high:
            raise ValueError(f"expected an integer from 0 to {high}")
    elif key in ("physics-hz", "camera-fps", "startup-timeout-s"):
        if type(value) is not int or value <= 0:
            raise ValueError("expected a positive integer")
        if key == "physics-hz" and value % 50:
            raise ValueError("expected a multiple of the 50 Hz servo rate")
        if key == "camera-fps" and value > 50:
            raise ValueError("cannot exceed the 50 Hz sensor rate")
    elif key == "simulator":
        simulator({"simulator": value})
    elif key == "primitives":
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(v, str) or v not in REGISTRY for v in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError("expected a nonempty list of distinct primitive names")
    elif not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("expected a non-empty string")
    return value


def validate(data, schema=DEFAULTS, prefix=""):
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping for {prefix or 'the profile'}")
    for key, value in data.items():
        if key not in schema:
            raise ValueError(f"Unknown option {prefix}{key}. See config.yaml for valid settings.")
        if key == "limits" and not prefix:
            data[key] = as_profile(resolve_limits(value))
        elif isinstance(schema[key], dict):
            validate(value, schema[key], key + ".")
        else:
            try:
                data[key] = checked(key, value, schema[key])
            except ValueError as exc:
                raise ValueError(f"{prefix}{key}: {exc}") from exc


def load(path):
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=ProfileLoader)
        # Migrate old option groups without ever altering task selection.
        if isinstance(data, dict) and "pickup" in data:
            if "supervision" in data:
                raise ValueError("Use only the supervision section")
            data["supervision"] = data.pop("pickup")
        validate(data)
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    result = GLOBAL | {"limits": as_profile(RobotLimits())} | data
    for name, fields in SECTIONS.items():
        defaults = dict.fromkeys(KEYS, False) if name == "tasks" and name in data else fields
        result[name] = defaults | data.get(name, {})
    return result


def boolean(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("use true or false")
    return value.lower() == "true"


def add_flags(parser, fields):
    for key, default in fields.items():
        if key == "real_robot":
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            group = parser.add_mutually_exclusive_group() if key == "open-browser" else parser
            group.add_argument(flag, dest=key, action=argparse.BooleanOptionalAction)
            if key == "open-browser":
                group.add_argument("--headless", dest=key, action="store_false")
        elif key in PAIRS:
            parser.add_argument(flag, dest=key, type=float, nargs=2, metavar=("X", "Y"))
        elif key == "primitives":
            parser.add_argument(flag, dest=key, type=lambda s: s.split(","), metavar="NAME,NAME")
        elif isinstance(default, int):
            parser.add_argument(flag, dest=key, type=int)
        elif key == "folder":
            parser.add_argument("folder", nargs="?")
        else:
            parser.add_argument(flag, dest=key)
        if default is None:
            parser.add_argument("--no-" + key, dest=key, action="store_const", const=None)


def resolve(command, data, argv):
    """Parse only supplied flags, keeping every section independent of the device."""
    parser = argparse.ArgumentParser(
        prog=f"./prometheus {command}",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        description="Override config.yaml. Use --config FILE to select another profile.",
        epilog="Use --show-config for a preview. Task numbers and names are listed by --list-stages.",
    )
    device = parser.add_mutually_exclusive_group()
    device.add_argument(
        "--real_robot",
        "--real-robot",
        nargs="?",
        type=boolean,
        const=True,
        help="Select the physical robot for all active tasks (default false)",
    )
    device.add_argument("--sim", "--no-real-robot", action="store_false", dest="real_robot")
    add_flags(parser, GLOBAL)
    groups = []
    if command == "coffee":
        groups += ["tasks", "scene", "supervision", "isaacsim"]
        parser.add_argument("--only-task", type=task_id, metavar="ID")
    elif command in SECTIONS:
        groups += [command]
    for section in groups:
        add_flags(parser, SECTIONS[section])
    cli = vars(parser.parse_args(argv))
    if "only_task" in cli:
        name = cli.pop("only_task")
        if cli.keys() & set(KEYS):
            parser.error("--only-task excludes individual task switches")
        data["tasks"] = {task: task == name for task in KEYS}
    if cli.get("execute") is False:
        data["supervision"] = SECTIONS["supervision"].copy()
    for section in groups:
        for key in SECTIONS[section]:
            if key in cli:
                data[section][key] = cli.pop(key)
    if cli.get("real_robot", data["real_robot"]):
        if "--preboiled-kettle" in argv:
            parser.error("--preboiled-kettle is for simulation only")
        if any(token.split("=")[0] in ("--cup", "--kettle", "--filter-xy") for token in argv):
            parser.error("A simulated placement cannot be used on the physical robot")
    data.update(cli)
    validate(data)
    if data["enable-poses"] and data["execute"]:
        parser.error("--enable-poses excludes --execute")
    # Accept old profiles and flags, but never let them select a fixed table.
    data["supervision"]["level-table"] = True
    if not data["execute"] and any(data["supervision"][k] for k in ("guide", "review")):
        parser.error("--guide and --review require --execute")
    return data
