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

from cli_config import DEFAULT_FILE, SCENE, load, resolve
from robot_limits import session_limits
from simulators import simulator
from task_machine import KEYS, TASKS, Blocked, plan

ROOT = Path(__file__).resolve().parent
COMMANDS = (
    "coffee",
    "local",
    "head",
    "gpt",
    "stages",
    "pickup",
    "pickup-check",
    "watch",
    "verify",
    "locate",
    "configure",
    "dex3",
)


def flags(settings):
    """One argument per scalar, even when a string begins with a dash."""
    args = []
    for key, value in settings.items():
        if value is None or value is False:
            continue
        if value is True:
            args.append("--" + key)
        elif key in SCENE:
            args.extend(["--" + key, *map(str, value)])
        else:
            args.append(f"--{key}={value}")
    return args


def vocabulary(opts, *, pickup=False):
    from pickup_primitives import PICKUP_CAPABILITIES
    from primitives import describe

    supervised = pickup or opts["real_robot"]
    caps = PICKUP_CAPABILITIES if supervised else simulator(opts).capabilities
    if opts["primitives"] is not None:
        caps = caps.restrict(opts["primitives"])
    scope = (
        "Supervised empty-mug pickup only. Fixed validated order and geometry."
        if supervised
        else "Full scene. Available origins depend on perception."
    )
    if opts["real_robot"]:
        scope += " Physical tasks 2–9 are observation only."
    return dict(
        device="Prometheus" if opts["real_robot"] else simulator(opts).label,
        scope=scope,
        **describe(caps),
    )


def station_args(opts, *, pickup=False):
    if pickup and opts["primitives"] is not None:
        from pickup_primitives import PICKUP_CAPABILITIES

        if not set(PICKUP_CAPABILITIES.ops) <= set(opts["primitives"]):
            raise ValueError("The supervised station needs pose, hand, shift and hold")
    args = [
        "--real" if opts["real_robot"] else "--sim",
        "--open-browser" if opts["open-browser"] else "--headless",
    ]
    args.extend(flags({k: opts[k] for k in ("port", "video", "list-stages")}))
    if opts["real_robot"]:
        args.extend(flags({k: opts[k] for k in ("robot-host", "calibration", "bench")}))
    elif pickup:
        args.extend(flags({"cup": opts["scene"]["cup"]}))
    if pickup:
        args.append("--pickup")
        args.extend(flags({k: opts[k] for k in ("enable-poses", "execute")}))
        if opts["execute"]:
            args.extend(flags(opts["pickup"]))
    return args


def script(name, args):
    os.execv(sys.executable, [sys.executable, name, *args])


def station(opts, *, pickup=False, handoff=False):
    # Stay in the process that owns the resolved settings, including during
    # the pickup-to-observation handoff. Calibration reads these limits too.
    import real

    return real.run_station(real.parse(station_args(opts, pickup=pickup)), handoff=handoff)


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
        if real:
            if any(opts["locate"].values()):
                raise ValueError("Use the live console's Locate mug control for physical I/O")
            return station(opts)
        import inspect_head

        inspect_head.main([f"runs/locate-{time_ns()}", *flags(opts["locate"] | opts["scene"])])
    elif command in ("pickup", "pickup-check"):
        if opts["resume"] or opts["start-at"] not in (None, KEYS[0]):
            raise ValueError("Use the coffee workflow for task resumption")
        return station(opts, pickup=True)


def legacy(argv):
    """Explicit compatibility paths for the archived five-stage clips and demos."""
    command = argv[0] if argv else ""
    if any(arg.split("=")[0] in ("--real_robot", "--real-robot") for arg in argv):
        return
    args = argv[1:] if command in ("head", "gpt") else argv
    if any(flag in args for flag in ("--dashboard-demo", "--dashboard-gpt")):
        if "--real" in args:
            raise ValueError("Select only one device")
        script("real.py", args)
    if not any(a.split("=")[0] in ("--through", "--stages") for a in argv):
        return
    if command in ("head", "gpt", "--real") and "--real" in args:
        script("real.py", args)
    if command in ("--list-stages", "stages"):
        script("stages.py", ["--list-stages", *argv[1:]])
    if command in ("local", "head", "gpt"):
        args = [a for a in argv[1:] if a != "--headless"]
        if any(a.startswith("--mode") for a in args):
            raise ValueError("Choose the mode with the command name")
        if "--headless" not in argv:
            args.append("--window")
        script("run.py", [f"runs/{command}-{time_ns()}", "--mode", command, *args])


def selection(opts):
    after = None
    if opts["resume"]:
        data = json.loads(Path(opts["resume"]).expanduser().read_text())
        expected = (
            "prometheus-observation/1" if opts["real_robot"] else simulator(opts).checkpoint_format
        )
        if (
            not isinstance(data, dict)
            or data.get("format") != expected
            or data.get("task") not in KEYS
        ):
            raise ValueError("Checkpoint does not match the selected robot or task format")
        after = data["task"]
    return plan(opts["tasks"], opts["start-at"], after)


def show(opts, selected):
    real = opts["real_robot"]
    print("Physical Prometheus" if real else simulator(opts).label + " · simulation")
    for t in TASKS:
        status = "enabled" if t in selected else "skipped"
        if t in selected and real:
            status = (
                ("supervised" if opts["execute"] else "read only")
                if t.number == 1
                else "external observation"
            )
        print(f"{t.number}  {t.id:24} {status:21} {t.title}")
    if selected:
        print("Required start:", selected[0].requirement)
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
        if not args.config and not args.show_config:
            legacy(rest)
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
    if (
        command in ("pickup", "pickup-check", "locate")
        and not opts["real_robot"]
        and opts["simulator"] != "mujoco"
    ):
        raise ValueError("This standalone station requires MuJoCo")
    if opts["list-primitives"]:
        print(json.dumps(vocabulary(opts, pickup=command in ("pickup", "pickup-check")), indent=2))
        return 0
    explicit = any(a.split("=")[0] in ("--real_robot", "--real-robot", "--real") for a in rest)
    if opts["real_robot"] and not explicit and not opts["list-stages"]:
        raise ValueError("Physical access requires --real_robot true on the command line")
    if command not in ("coffee", "local", "head", "gpt", "stages"):
        if opts["list-stages"] and command not in ("pickup", "pickup-check"):
            show(opts, selection(opts))
            return 0
        tool(command, opts)
        return 0
    selected = selection(opts)
    if opts["enable-poses"] and (opts["resume"] or TASKS[0] not in selected):
        raise ValueError(
            "Pose preparation requires task 1 without a checkpoint. "
            "Use pickup --enable-poses separately before a later task."
        )
    show(opts, selected)
    if opts["enable-poses"]:
        print("Pose preparation only. Restart without --enable-poses for the workflow.")
    if opts["list-stages"] or not selected:
        return 0
    if opts["real_robot"] and (
        opts["enable-poses"] or selected == TASKS[:1] and not opts["resume"]
    ):
        station(opts, pickup=True)
        return 0
    if not opts["real_robot"] and not opts["execute"] and not opts["open-browser"]:
        print("Preview only. Use --execute to run the simulation.")
        return 0
    if opts["real_robot"] and opts["execute"] and selected[0] == TASKS[0]:
        # The existing supervised controller owns the motion lease through
        # task 1. Close that station before opening any observation session.
        print(
            "Only pickup has a motor driver. Subsequent tasks require external observation.",
            flush=True,
        )
        reference = station(opts, pickup=True, handoff=True)
        if reference is None:
            raise Blocked("No confirmed pickup reference. Sequence stopped.")
        # A gap requires an independent observation of its missing result.
        # The measured end of task 1 can only be used as a reference for task 2.
        opts = opts | {
            "resume": str(reference) if selected[1].number == 2 else None,
            "start-at": selected[1].id,
            "execute": False,
        }
    if opts["real_robot"]:
        print(
            "Read-only Prometheus station. Record observed tasks with local confirmation. "
            "No actuator commands for tasks 2–9.",
            flush=True,
        )
    from workflow import run

    return run(opts)


if __name__ == "__main__":
    sys.exit(main())
