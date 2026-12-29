"""Select one device for all tasks. Offline tools remain explicit subcommands."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import time_ns

try:
    import yaml
except ModuleNotFoundError:
    raise SystemExit("Missing PyYAML. Install requirements.txt in .venv.") from None

from cli_config import DEFAULT_FILE, load, resolve
from robot_limits import session_limits
from simulators import backend_id, device_label, supports_bench
from task_machine import KEYS, TASKS, Blocked, plan

ROOT = Path(__file__).resolve().parent
COMMANDS = ("coffee", "watch", "verify", "locate", "configure", "dex3")


def flags(settings):
    """One argument per scalar, even when a string begins with a dash."""
    args = []
    for key, value in settings.items():
        if value is None or value is False:
            continue
        if value is True:
            args.append("--" + key)
        else:
            args.append(f"--{key}={value}")
    return args


def vocabulary(opts):
    from pickup_primitives import PICKUP_CAPABILITIES
    from primitives import describe

    caps = PICKUP_CAPABILITIES
    scope = "Supervised empty-mug lift and continuous hold."
    if supports_bench(opts):
        from coffee_capabilities import INSTRUMENTED

        caps = INSTRUMENTED
        scope = "Instrumented bench. Task 1 uses six constrained primitives. Later tasks use Astra batches."
    if opts["primitives"] is not None:
        caps = caps.restrict(opts["primitives"])
    return dict(
        device=device_label(opts),
        scope=scope,
        **describe(caps),
    )


def script(name, args):
    os.execv(sys.executable, [sys.executable, name, *args])


def tool(command, opts):
    real = opts["real_robot"]
    if command in ("watch", "verify") and real:
        raise ValueError(f"{command} is an offline archive tool")
    if command == "watch":
        script("player.py", ["demo/videos", *flags(opts["watch"])])
    elif command == "verify":
        script("verify.py", ["--", opts["verify"]["folder"]])
    elif command == "configure":
        if opts["configure"]["read-d435i"] and not real:
            raise ValueError("Reading a live camera requires --real_robot true")
        import setup_station

        setup_station.main(
            flags(opts["configure"] | {"bench": opts["bench"], "robot-host": opts["robot-host"]})
        )
    elif command == "dex3":
        if not real:
            raise ValueError("Reading physical hand pressure requires --real_robot true")
        import dex3_pressure

        dex3_pressure.main(flags(opts["dex3"] | {"robot-host": opts["robot-host"]}))
    elif command == "locate":
        if real or not opts["locate"]["image"]:
            raise ValueError(
                "Use locate --image FILE for a saved photo or start the task from the console"
            )
        import inspect_head

        inspect_head.main([f"runs/locate-{time_ns()}", *flags(opts["locate"])])


def selection(opts):
    after = None
    if opts["resume"]:
        data = json.loads(Path(opts["resume"]).expanduser().read_text())
        if (
            not isinstance(data, dict)
            or data.get("format") != "prometheus-observation/1"
            or data.get("backend") != backend_id(opts)
            or data.get("task") not in KEYS
        ):
            raise ValueError("Checkpoint does not match the selected robot or task format")
        after = data["task"]
    return plan(opts["tasks"], opts["start-at"], after)


def show(opts, selected):
    print(device_label(opts))
    instrumented = supports_bench(opts) if opts["execute"] and not opts["resume"] else False
    for t in TASKS:
        status = "skipped"
        if t in selected:
            status = "read only"
            if opts["execute"] and not opts["resume"]:
                status = "Astra" if t.number == 1 or instrumented else "I/O unavailable"
                if t.number > 1 and instrumented and opts["real_robot"]:
                    status = "I/O check required"
            elif t.number == 1:
                status = "arm poses and preview" if opts["enable-poses"] else "plan only"
        print(f"{t.number}  {t.id:24} {status:21} {t.title}")
    if selected:
        print("Required start:", selected[0].requirement)
        if (opts["execute"] and not opts["resume"] and not instrumented
                and any(task.number > 1 for task in selected)):
            print("Tasks 2–9 require verified bilateral control and bench measurements.")
            if selected[0].number == 1:
                print("After the lift the robot will hold the mug until Stop. Stopping can release it.")
        if not opts["real_robot"] and not opts["resume"]:
            if opts["scene"]["preboiled-kettle"]:
                print("Simulation: freshly boiled water at Init tasks. Normal cooling follows.")
            elif TASKS[4] in selected and TASKS[2] not in selected and TASKS[3] not in selected:
                print("Simulation: cold kettle. Use --preboiled-kettle to skip tasks 3 and 4 before task 5.")
    else:
        print("No tasks selected.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./prometheus", add_help=False, allow_abbrev=False)
    parser.add_argument("--config", action="append", type=Path)
    parser.add_argument("--show-config", action="store_true")
    args, rest = parser.parse_known_args(argv)
    if args.config and len(args.config) > 1:
        parser.error("choose a single --config FILE")
    path = args.config[0].expanduser().absolute() if args.config else DEFAULT_FILE
    os.chdir(ROOT)
    try:
        command = rest.pop(0) if rest and not rest[0].startswith("-") else "coffee"
        if command not in COMMANDS:
            raise ValueError(f"Unknown command {command!r}. Run ./prometheus --help")
        opts = resolve(command, load(path), rest)
        if args.show_config:
            print(yaml.safe_dump(opts, sort_keys=False), end="")
            return 0
        with session_limits(opts["limits"]):
            return dispatch(command, opts, rest)
    except (Blocked, ValueError, OverflowError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


def dispatch(command, opts, rest):
    if opts["list-primitives"]:
        print(json.dumps(vocabulary(opts), indent=2))
        return 0
    if not opts["list-stages"]:
        explicit = any(a.split("=")[0] in ("--real_robot", "--real-robot") for a in rest)
        if opts["real_robot"] and not explicit:
            raise ValueError("Physical access requires --real_robot true on the command line")
        if command != "coffee":
            tool(command, opts)
            return 0
    selected = selection(opts)
    if opts["enable-poses"] and (opts["resume"] or TASKS[0] not in selected):
        raise ValueError("Pose preparation requires task 1 without a checkpoint.")
    if TASKS[0] in selected and opts["primitives"] is not None:
        from pickup_primitives import PICKUP_CAPABILITIES

        if not set(PICKUP_CAPABILITIES.ops) <= set(opts["primitives"]):
            raise ValueError("Task 1 requires pose, hand, shift and hold")
    show(opts, selected)
    if opts["list-stages"] or not selected:
        return 0
    from workflow import run

    return run(opts, selected)


if __name__ == "__main__":
    sys.exit(main())
