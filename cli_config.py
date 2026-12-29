"""Typed Prometheus profiles. No robot, model, graphics or network imports."""

import argparse
import math
from pathlib import Path

import yaml

from stages import needs_human, validate

DEFAULT_FILE = Path(__file__).with_name("config.yaml")
HOST = "192.168.123.164"
STAGE_FLAGS = {"through": None, "stages": None, "list-stages": False}
SCENE = {"cup": None, "filter-xy": None, "kettle": None}
MONITOR = {
    "port": 0,
    "open-browser": True,
    "video": False,
    "robot-host": None,
    "calibration": None,
    "bench": None,
    "list-stages": False,
}

# A selected file is independent of edits in config.yaml. These defaults preserve
# the original launcher behavior for keys omitted from a partial profile.
DEFAULTS = {
    "pickup": {
        "real": False,
        "execute": False,
        "guide": False,
        "review": False,
        "level-table": False,
        "cup": None,
        "enable-poses": False,
        **MONITOR,
        **STAGE_FLAGS,
    },
    "simulation": {
        "window": True,
        "video": False,
        **STAGE_FLAGS,
        "wait-for-human": False,
        **SCENE,
    },
    "dashboard": {
        **MONITOR,
        "port": 8091,
        "open-browser": False,
        **STAGE_FLAGS,
        "initial-pose": False,
        "execute": False,
    },
    "monitor": MONITOR,
    "locate": {"image": None, "only": None, **SCENE},
    "watch": {"stage": 0, "verify": False},
    "configure": {
        "bench": None,
        "zed": None,
        "robot-host": HOST,
        "read-d435i": False,
        "d435i-urdf": None,
        "replace": False,
    },
    "dex3": {"robot-host": HOST, "guided": False},
    "verify": {"folder": "demo"},
}
COMMANDS = {
    "pickup": "pickup",
    "local": "simulation",
    "gpt": "simulation",
    "head": "simulation",
    "stages": "simulation",
    "real": "dashboard",
    "dashboard-demo": "dashboard",
    "dashboard-gpt": "dashboard",
    "coffee": "monitor",
    "pickup-check": "monitor",
    "locate": "locate",
    "watch": "watch",
    "configure": "configure",
    "dex3": "dex3",
    "verify": "verify",
}
INVERSE = {"real": "--sim", "open-browser": "--headless", "window": "--headless"}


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


def check_value(key, value, default):
    if value is None and default is None:
        return None
    if isinstance(default, bool):
        if type(value) is not bool:
            raise ValueError("expected true or false")
    elif key in SCENE:
        if not (
            isinstance(value, list)
            and len(value) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in value)
        ):
            raise ValueError("expected a finite [X, Y] pair in meters")
    elif key == "stages":
        if type(value) is int:
            value = [value]
        if isinstance(value, str):
            value = [int(v) for v in value.split(",")]
        if not isinstance(value, list) or not all(type(v) is int for v in value):
            raise ValueError("expected a list of integer stage numbers")
        validate(value)
    elif key in ("through", "stage", "port"):
        low, high = {"through": (1, 5), "stage": (0, 5), "port": (0, 65535)}[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"expected an integer from {low} to {high}")
    elif not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("expected a non-empty string")
    return value


def load(path: Path):
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=ProfileLoader)
        if not isinstance(data, dict):
            raise ValueError("expected a YAML mapping of command sections")
        command = data.pop("command", "watch")
        if not isinstance(command, str) or command not in COMMANDS:
            raise ValueError(f"unknown command {command!r}")
        for section, values in data.items():
            if section not in DEFAULTS or not isinstance(values, dict):
                raise ValueError(f"expected a known section with a mapping, got {section!r}")
            for key, value in values.items():
                if key not in DEFAULTS[section]:
                    raise ValueError(f"unknown option {section}.{key}")
                try:
                    values[key] = check_value(key, value, DEFAULTS[section][key])
                except ValueError as exc:
                    raise ValueError(f"{section}.{key}: {exc}") from exc
        return command, data
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def overrides(command, argv):
    """Only explicitly supplied CLI keys participate in the merge."""
    parser = argparse.ArgumentParser(
        prog=f"./prometheus {command}",
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        description=f"Override the {COMMANDS[command]} section of config.yaml.",
        epilog="Use --config FILE to select a profile, --show-config to preview it. "
        "See config.yaml for flag descriptions and units.",
    )
    for key, default in DEFAULTS[COMMANDS[command]].items():
        if command == "stages" and key not in (*STAGE_FLAGS, "wait-for-human"):
            continue
        flag = "--" + key
        if isinstance(default, bool):
            group = parser.add_mutually_exclusive_group() if key in INVERSE else parser
            group.add_argument(flag, dest=key, action=argparse.BooleanOptionalAction)
            if key in INVERSE:
                group.add_argument(INVERSE[key], dest=key, action="store_false")
        elif key in SCENE:
            parser.add_argument(flag, dest=key, type=float, nargs=2, metavar=("X", "Y"))
        elif key == "stages":
            parser.add_argument(flag, dest=key, nargs="+", metavar="N")
        elif key in ("stage", "through", "port"):
            parser.add_argument(flag, dest=key, type=int)
        elif key == "folder":
            parser.add_argument("folder", nargs="?")
        else:
            parser.add_argument(flag, dest=key)
        if default is None:
            parser.add_argument("--no-" + key, dest=key, action="store_const", const=None)
    cli = vars(parser.parse_args(argv))
    if cli.get("stages"):
        cli["stages"] = ",".join(cli["stages"])
    return cli


def resolve(command, data, argv):
    section = COMMANDS[command]
    defaults = DEFAULTS[section]
    opts = defaults | data.get(section, {})
    cli = overrides(command, argv)
    for key, value in cli.items():
        cli[key] = check_value(key, value, defaults[key])
    if cli.get("stages") and "through" not in cli:
        opts["through"] = None
    if cli.get("through") and "stages" not in cli:
        opts["stages"] = None
    if section == "simulation" and ("through" in cli or "stages" in cli):
        if not needs_human(cli.get("stages") or []):
            opts["wait-for-human"] = False
    if command == "pickup":
        # Changing devices never transfers motion authority, sensor profiles or placements.
        changing_device = "real" in cli and cli["real"] != opts["real"]
        if changing_device:
            for key in ("execute", "enable-poses", "robot-host", "bench", "calibration", "cup"):
                opts[key] = defaults[key]
        if cli.get("execute") is False or (changing_device and not cli.get("execute")):
            for key in ("guide", "review", "level-table"):
                opts[key] = False
    if section == "dashboard" and cli.get("execute") is False:
        opts["initial-pose"] = False
    opts.update(cli)
    if opts.get("through") and opts.get("stages"):
        raise ValueError("choose --through or --stages, not both")
    if section in ("pickup", "dashboard"):
        if opts["through"] not in (None, 1) or opts["stages"] not in (None, [1]):
            raise ValueError("Only stage 1 is supported in this console")
    if section == "simulation" and opts["wait-for-human"] and not needs_human(opts["stages"] or []):
        raise ValueError("--wait-for-human requires a plan such as --stages 1,2,4,5")
    if command == "pickup":
        if opts["real"] and opts["cup"] is not None:
            raise ValueError("--cup is available only on the simulated robot")
        if not opts["real"] and any(
            opts[k] is not None for k in ("robot-host", "bench", "calibration")
        ):
            raise ValueError("simulation cannot use physical connection or calibration options")
        if opts["enable-poses"] and (not opts["real"] or opts["execute"]):
            raise ValueError("--enable-poses requires --real and excludes --execute")
        if not opts["execute"] and (opts["guide"] or opts["review"] or opts["level-table"]):
            raise ValueError("--guide, --review and --level-table require --execute")
    if command == "stages":
        opts = {k: opts[k] for k in (*STAGE_FLAGS, "wait-for-human")}
        opts["list-stages"] = True
    return opts
