"""Stage selection shared by the launcher, skill policy, recorder and verifier."""

import argparse

STAGES = (
    ("Mug", "Pick up the mug"),
    ("Dripper", "Place the mug under the dripper"),
    ("Switch", "Turn on the kettle"),
    ("Kettle", "Pick up the kettle"),
    ("Pour", "Pour into the dripper"),
)
ALL_STAGES = tuple(range(1, len(STAGES) + 1))

# Robot command -> (stage, visual landmark). Human assistance has no robot command.
ACTIONS = {
    "reach_mug": (1, "mug"),
    "lift_mug": (1, None),
    "place_and_release": (2, "grounds"),
    "press_switch": (3, "switch"),
    "reach_handle": (4, "lid"),
    "lift_kettle": (4, None),
    "tilt_and_pour": (5, "grounds"),
    "return_upright": (5, None),
}


def commands_for(stages):
    return tuple(cmd for cmd, (stage, _) in ACTIONS.items() if stage in stages)


def needs_human(stages):
    return 4 in stages and 3 not in stages


def validate(stages):
    stages = tuple(stages)
    if not stages or any(i not in ALL_STAGES for i in stages):
        raise ValueError("Choose stage numbers from 1 to 5.")
    if tuple(sorted(set(stages))) != stages:
        raise ValueError("List each stage once in increasing order.")
    for stage, required in ((2, 1), (4, 2), (5, 4)):
        if stage in stages and required not in stages:
            raise ValueError(f"Stage {stage} requires stage {required} in the same episode.")
    return stages


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--through", choices=ALL_STAGES, type=int, help="Stop after this stage")
    group.add_argument("--stages", nargs="+", metavar="N", help="Robot stages, e.g. 1,2,4,5")
    parser.add_argument("--list-stages", action="store_true", help="Show plan and exit")
    parser.add_argument(
        "--wait-for-human",
        action="store_true",
        help="Pause for Enter before simulating human assistance in stage 3",
    )


def selected(parser, args):
    if args.stages is None:
        stages = ALL_STAGES[: args.through]
    else:
        try:
            numbers = [int(n) for group in args.stages for n in group.split(",")]
        except ValueError:
            parser.error("Use stage numbers such as --stages 1,2,4,5.")
        try:
            stages = validate(numbers)
        except ValueError as exc:
            parser.error(str(exc))
    if args.wait_for_human and not needs_human(stages):
        parser.error("--wait-for-human requires a plan such as --stages 1,2,4,5.")
    return stages


def show(stages, wait=False):
    print("Coffee preparation in MuJoCo")
    for i, (_, title) in enumerate(STAGES, 1):
        if i == 3 and needs_human(stages):
            actor = "Human (Enter)" if wait else "Human (simulated)"
        else:
            actor = "Prometheus" if i in stages else "Omitted"
        print(f"  {i}  {title:<36} {actor}")
    print("Robot stages   " + ",".join(map(str, stages)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    args = parser.parse_args()
    show(selected(parser, args), args.wait_for_human)
