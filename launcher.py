"""Resolve one profile and dispatch to an existing Prometheus entry point."""

import argparse
import os
import sys
from pathlib import Path
from time import time_ns

try:
    import yaml
except ModuleNotFoundError:
    raise SystemExit(
        "Missing PyYAML. Run uv pip install --python .venv/bin/python -r requirements.txt"
    ) from None

from cli_config import COMMANDS, DEFAULT_FILE, SCENE, load, resolve

ROOT = Path(__file__).resolve().parent
CONSOLES = ("--real", "--dashboard-demo", "--dashboard-gpt")


def select_command(default, argv):
    """Accept the original console shortcuts as well as a command in YAML."""
    command = default
    if argv and not argv[0].startswith("-"):
        command = argv.pop(0)
    elif command == "watch" and argv and argv[0] == "--list-stages":
        command = "stages"
    elif argv and argv[0] in CONSOLES and (command != "pickup" or argv[0] != "--real"):
        command = argv.pop(0)[2:]
    if command in ("head", "gpt"):
        modes = [flag for flag in CONSOLES if flag in argv]
        if len(modes) > 1:
            raise ValueError("select only one console mode")
        if modes:
            argv.remove(modes[0])
            command = modes[0][2:]
    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}. Run ./prometheus --help")
    return command


def invocation(command, options):
    """Produce an argument vector. A YAML value can never add a command or a switch."""
    opts = options.copy()
    section = COMMANDS[command]
    if command == "verify":
        return ["verify.py", "--", opts["folder"]]
    if command == "watch":
        args = ["player.py", "demo/videos"]
    elif command == "stages":
        args = ["stages.py"]
    elif command == "locate":
        args = ["inspect_head.py", f"runs/locate-{time_ns()}"]
    elif command == "dex3":
        args = ["dex3_pressure.py"]
    elif command == "configure":
        args = ["setup_station.py"]
    elif section == "simulation":
        args = ["run.py", f"runs/{command}-{time_ns()}", "--mode", command]
    else:
        if command == "pickup":
            args = ["real.py", "--pickup", "--real" if opts.pop("real") else "--sim"]
        elif section == "monitor":
            args = [
                "real.py",
                "--real",
                "--coffee-console" if command == "coffee" else "--stages=1",
            ]
        else:
            args = ["real.py", "--" + command]
        args.append("--open-browser" if opts.pop("open-browser") else "--headless")
    for key, value in opts.items():
        if value is None or value is False:
            continue
        if value is True:
            args.append("--" + key)
        elif key in SCENE:
            args.extend(["--" + key, *map(str, value)])
        elif key == "stages":
            args.append("--stages=" + ",".join(map(str, value)))
        else:
            args.append(f"--{key}={value}")
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./prometheus", add_help=False, allow_abbrev=False)
    parser.add_argument("--config", action="append", type=Path)
    parser.add_argument("--show-config", action="store_true")
    global_args, rest = parser.parse_known_args(argv)
    if global_args.config and len(global_args.config) > 1:
        parser.error("choose a single --config FILE")
    path = global_args.config[0].expanduser() if global_args.config else DEFAULT_FILE
    try:
        default, data = load(path)
        command = select_command(default, rest)
        opts = resolve(command, data, rest)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if global_args.show_config:
        print(
            yaml.safe_dump({"command": command, COMMANDS[command]: opts}, sort_keys=False), end=""
        )
        return
    # Preserve pickup's hardware opt-in even if the shared file changes on git pull.
    # A deliberately selected station profile can specify the device itself.
    if (
        command == "pickup"
        and opts["real"]
        and not opts["list-stages"]
        and not global_args.config
        and "--real" not in rest
    ):
        parser.error("physical pickup requires --real or an explicitly selected --config FILE")
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, *invocation(command, opts)])


if __name__ == "__main__":
    main()
