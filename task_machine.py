"""Nine ordered coffee tasks shared by the simulator and the physical station."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Task:
    number: int
    id: str
    title: str
    result: str

    @property
    def predecessor(self):
        return TASKS[self.number - 2].id if self.number > 1 else "initial"

    @property
    def requirement(self):
        if self.number == 1:
            return "Ready posture, empty open hands and an upright empty mug in reach."
        return TASKS[self.number - 2].result


TASKS = (
    Task(1, "pick_up_mug", "Pick up the mug", "Empty mug lifted upright in the right hand."),
    Task(
        2,
        "place_mug_under_filter",
        "Place the mug under the filter",
        "Mug centered under the filter, released and right hand clear.",
    ),
    Task(
        3,
        "turn_on_kettle",
        "Turn on the kettle",
        "Kettle on its base, heating started, hand clear of the switch.",
    ),
    Task(
        4,
        "wait_for_boil",
        "Wait for the water to boil",
        "Boiling confirmed, heater off, kettle upright on its base.",
    ),
    Task(
        5,
        "pick_up_kettle",
        "Pick up the kettle",
        "Hot kettle lifted upright by its handle, mug still under the filter.",
    ),
    Task(
        6,
        "pour_water",
        "Pour hot water over the grounds",
        "Coffee in the mug, flow stopped and kettle held upright after pouring.",
    ),
    Task(
        7,
        "return_kettle",
        "Return the kettle to its base",
        "Kettle on its original base, hand withdrawn, coffee drained into the mug.",
    ),
    Task(
        8,
        "pick_up_coffee",
        "Pick up the filled mug",
        "Filled mug held clear of the filter, upright in the right hand.",
    ),
    Task(
        9,
        "serve_coffee",
        "Set the mug down for pickup",
        "Filled mug upright at the serving position, released and hand withdrawn.",
    ),
)
KEYS = tuple(t.id for t in TASKS)


def task_id(value):
    if type(value) is int or isinstance(value, str) and value.isdecimal():
        if 1 <= int(value) <= len(TASKS):
            return TASKS[int(value) - 1].id
    elif isinstance(value, str) and value.replace("-", "_") in KEYS:
        return value.replace("-", "_")
    raise ValueError(f"Unknown task {value!r}. Choose 1–9 or a task name.")


def plan(flags, start=None, after=None):
    """Use canonical order. A checkpoint skips everything already completed."""
    first = KEYS.index(task_id(start)) if start is not None else 0
    if after is not None:
        boundary = KEYS.index(after) + 1
        if start is not None and first < boundary:
            raise ValueError("The checkpoint is already past the requested start.")
        first = max(first, boundary)
    return tuple(t for t in TASKS[first:] if flags.get(t.id, False))


class Blocked(RuntimeError):
    """The next task cannot proceed from the measured state."""


class TaskIO(Protocol):
    def check(self, task: Task, *, before: bool) -> None:
        """Raise Blocked if the required conditions cannot be verified."""

    def perform(self, task: Task) -> None: ...
    def commit(self, task: Task) -> None: ...


class Machine:
    """A task advances exactly once and only after its postcondition and checkpoint."""

    def __init__(self, selected, notify=lambda: None):
        self.selected = selected
        self.notify = notify
        self.status = {t.id: "pending" if t in selected else "skipped" for t in TASKS}
        self.current = selected[0] if selected else None

    def rows(self):
        return [
            dict(
                number=t.number,
                id=t.id,
                title=t.title,
                requirement=t.requirement,
                status=self.status[t.id],
            )
            for t in TASKS
        ]

    def run(self, port: TaskIO, *, external=False):
        while self.current is not None:
            task = self.current
            if self.status[task.id] != "pending":
                raise Blocked("Start a new session with a verified observation before retrying.")
            try:
                self.notify()
                port.check(task, before=True)
                self.status[task.id] = "running"
                self.notify()
                port.perform(task)
                port.check(task, before=False)
                port.commit(task)
            except BaseException as exc:
                status = "blocked" if isinstance(exc, Blocked) else "failed"
                if isinstance(exc, (InterruptedError, KeyboardInterrupt)):
                    status = "stopped"
                self.status[task.id] = status
                self.notify()
                raise
            witnessed = external(task) if callable(external) else external
            self.status[task.id] = "observed" if witnessed else "passed"
            self.current = next((t for t in self.selected if self.status[t.id] == "pending"), None)
            self.notify()
