"""Exercise the common observation protocol using synthetic RGB-D and joint samples."""

import json

import numpy as np
import pytest

import task_hardware as hw
from task_machine import TASKS, Blocked, Machine


@pytest.fixture
def robot(observation_robot):
    return observation_robot


def legacy_lift(robot, folder):
    """Build a pre-hold checkpoint to exercise the existing observation reader."""
    return hw._write(folder, robot, TASKS[0], hw._observe(robot), "supervised_pickup")


def test_held_checkpoint_requires_continuous_control_and_fresh_evidence(robot, tmp_path):
    with pytest.raises(Blocked, match="no longer active"):
        hw.save_pickup_reference(robot, tmp_path, verify=lambda _: None)
    robot.body.armed = robot.state.gpio_ok = True
    robot.state.panic = False
    verified = []
    path = hw.save_pickup_reference(robot, tmp_path, verify=verified.append)
    assert len(verified) == 2
    record = json.loads(path.read_text())
    assert record["source"] == "supervised_hold"
    assert record["observation"]["stop_latched"] is False
    with pytest.raises(Blocked, match="unarmed"):
        hw.ObservedTasks(robot, tmp_path, path, lambda *_: None)
    robot.body.armed = False
    observer = hw.ObservedTasks(robot, tmp_path, path, lambda *_: None)
    assert observer.after == TASKS[0].id
    record.pop("sha256")
    record["observation"]["stop_latched"] = True
    record["sha256"] = hw._checksum(record)
    path.write_text(json.dumps(record))
    with pytest.raises(Blocked, match="Invalid robot observation"):
        hw.ObservedTasks(robot, tmp_path, path, lambda *_: None)


def test_all_tasks_can_be_observed_without_motion(robot, tmp_path):
    witnessed = []
    port = hw.ObservedTasks(robot, tmp_path, None, lambda path, _: witnessed.append(path))
    machine = Machine(TASKS)
    machine.run(port, external=True)
    assert set(machine.status.values()) == {"observed"}
    assert witnessed == ["/api/check-entry", "/api/confirm-external"] * len(TASKS)
    for task in TASKS:
        path = tmp_path / "checkpoints" / f"{task.number:02d}-{task.id}.json"
        reference = json.loads(path.read_text())
        assert reference["format"] == "prometheus-observation/1"
        assert reference["backend"] == robot.backend
        assert reference["station"] == robot.label
        assert reference["source"] == "operator"


def test_observe_arbitrary_start_external_gap_and_latched_stop(robot, tmp_path):
    witnessed = []

    def confirm(path, text):
        witnessed.append((path, text))
        if path == "/api/check-entry" and len(witnessed) == 3:
            robot.state.q[17] = 0.7  # operator supplied intermediate state

    port = hw.ObservedTasks(robot, tmp_path, None, confirm)
    machine = Machine([TASKS[1], TASKS[3]])
    machine.run(port, external=True)
    assert machine.status["turn_on_kettle"] == "skipped"
    assert machine.status["wait_for_boil"] == "observed"
    assert port.after == "wait_for_boil" and port.metrics()["Stop"] == "Latched"
    assert [path for path, _ in witnessed] == ["/api/check-entry", "/api/confirm-external"] * 2
    assert TASKS[0].result in witnessed[0][1] and TASKS[2].result in witnessed[2][1]
    path = tmp_path / "checkpoints/04-wait_for_boil.json"
    saved = json.loads(path.read_text())
    assert saved["source"] == "operator" and saved["observation"]["stop_latched"]
    assert saved["observation"]["pose_rad"]["left_arm"][2] == 0.7
    assert "target" not in saved and "integration" not in saved
    with pytest.raises(Blocked):
        port.commit(TASKS[3])


def test_accept_old_teaching_record_with_current_matching_feedback(robot, tmp_path):
    path = legacy_lift(robot, tmp_path)
    assert path.name == "01-pick_up_mug.json"
    robot.clock.sleep(48 * 3600)
    robot.state.q[30] = 0.02
    port = hw.ObservedTasks(robot, tmp_path, path, lambda *_: None)
    assert port.after == TASKS[0].id
    machine = Machine([TASKS[1]])
    machine.run(port, external=True)
    assert machine.status[TASKS[1].id] == "observed"


def test_in_session_handoff_allows_gap_and_requires_new_entry(robot, tmp_path):
    path = legacy_lift(robot, tmp_path)
    witnessed = []
    port = hw.ObservedTasks(robot, tmp_path, None, lambda p, t: witnessed.append((p, t)))
    assert port.continue_from(path) is port
    assert port.after == TASKS[0].id and port.reference["stop_latched"]
    robot.state.q[30] = 0.7  # Changed by the external operator during the gap.
    machine = Machine([TASKS[2]])
    machine.run(port, external=True)
    assert machine.status[TASKS[1].id] == "skipped"
    assert machine.status[TASKS[2].id] == "observed"
    assert witnessed[0][0] == "/api/check-entry" and TASKS[1].result in witnessed[0][1]
    assert witnessed[1][0] == "/api/confirm-external"
    with pytest.raises(Blocked, match="new observation session"):
        port.continue_from(path)


def test_in_session_handoff_checks_pose_for_immediate_successor(robot, tmp_path):
    path = legacy_lift(robot, tmp_path)
    port = hw.ObservedTasks(robot, tmp_path, None, lambda *_: None).continue_from(path)
    robot.state.q[30] = 0.7
    with pytest.raises(Blocked, match="right_arm"):
        Machine([TASKS[1]]).run(port, external=True)


def test_handoff_requires_supervised_reference_with_confirmed_stop(robot, tmp_path):
    def create():
        return hw.ObservedTasks(robot, tmp_path, None, lambda *_: None)

    Machine([TASKS[0]]).run(create(), external=True)
    path = tmp_path / "checkpoints/01-pick_up_mug.json"
    with pytest.raises(Blocked, match="supervised lift"):
        create().continue_from(path)
    path = legacy_lift(robot, tmp_path)
    data = json.loads(path.read_text())
    data.pop("sha256")
    data["observation"]["stop_latched"] = False
    data["sha256"] = hw._checksum(data)
    path.write_text(json.dumps(data))
    with pytest.raises(Blocked, match="Invalid robot observation"):
        create().continue_from(path)


@pytest.mark.parametrize(
    "issue",
    ["stale", "frozen", "arm", "fingers", "waist", "imu", "moving", "nan", "optics", "hand_time"],
)
def test_resume_requires_fresh_stable_measurements_after_attestation(robot, tmp_path, issue):
    path = legacy_lift(robot, tmp_path)
    state = robot.state
    if issue in ("stale", "frozen"):
        setattr(robot.camera, issue, True)
    elif issue == "arm":
        state.q[29] = 0.05
    elif issue == "fingers":
        state.q[36] = 0.20
    elif issue == "waist":
        state.q[12] = 0.012
    elif issue == "imu":
        state.rpy[0] = 0.02
    elif issue == "moving":
        state.dq[16] = 0.40
    elif issue == "nan":
        state.q[12] = np.nan
    elif issue == "optics":
        robot.camera.optics["fx"] += 1
    elif issue == "hand_time":
        state.fingers_stuck = True
    calls = []
    port = hw.ObservedTasks(robot, tmp_path, path, lambda p, _: calls.append(p))
    machine = Machine([TASKS[1]])
    with pytest.raises(Blocked):
        machine.run(port, external=True)
    assert machine.status[TASKS[1].id] == "blocked"
    assert calls == ["/api/check-entry"]
    assert list((tmp_path / "checkpoints").iterdir()) == [path]


def test_external_confirmation_does_not_replace_sensor_checks(robot, tmp_path):
    def confirm(path, _):
        if path == "/api/confirm-external":
            robot.camera.frozen = True

    port = hw.ObservedTasks(robot, tmp_path, None, confirm)
    with pytest.raises(Blocked, match="Repeated"):
        Machine([TASKS[6]]).run(port, external=True)
    assert not (tmp_path / "checkpoints").exists()


def test_reject_wrong_reference_device_task_and_writable_session(robot, tmp_path):
    reference = legacy_lift(robot, tmp_path)

    def create():
        return hw.ObservedTasks(robot, tmp_path, reference, lambda *_: None)

    with pytest.raises(Blocked, match="preceding task"):
        Machine([TASKS[2]]).run(create(), external=True)
    robot.label = "different station"
    with pytest.raises(Blocked, match="station"):
        create()
    robot.label = "fixture"
    backend = robot.backend
    robot.backend = "sim" if backend == "real" else "real"
    with pytest.raises(Blocked, match="backend"):
        create()
    robot.backend = backend
    data = json.loads(reference.read_text())
    data["task"] = TASKS[2].id
    reference.write_text(json.dumps(data))
    with pytest.raises(Blocked, match="Damaged"):
        create()
    reference.write_text('{"format":"prometheus-mujoco-coffee/1"}')
    with pytest.raises(Blocked, match="observation checkpoint"):
        create()
    robot.body.armed = True
    with pytest.raises(Blocked, match="unarmed"):
        create()
    robot.body.armed = False
    robot.body.writable = True
    with pytest.raises(Blocked, match="read-only"):
        create()
    robot.state.panic = False
    with pytest.raises(Blocked, match="no longer active"):
        hw.save_pickup_reference(robot, tmp_path, verify=lambda _: None)


@pytest.mark.parametrize("declined", ["/api/check-entry", "/api/confirm-external"])
def test_operator_can_decline_either_attestation(robot, tmp_path, declined):
    port = hw.ObservedTasks(robot, tmp_path, None, lambda path, _: path != declined)
    with pytest.raises(Blocked, match="declined"):
        Machine([TASKS[8]]).run(port, external=True)
    assert not (tmp_path / "checkpoints").exists()
