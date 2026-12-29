"""Test the physical observation protocol using only synthetic RGB-D and joint samples."""

import base64
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import task_hardware as hw
from robot_signals import Frame
from task_machine import TASKS, Blocked, Machine


class Clock:
    now = 100.0

    def time(self):
        return self.now + 1_700_000_000

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def robot(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(hw, "time", clock)
    state = SimpleNamespace(
        q=np.zeros(43),
        dq=np.zeros(43),
        rpy=np.zeros(3),
        panic=True,
        gpio_ok=False,
        mode="loco",
        thermal_block="",
        fingers_stuck=False,
    )
    camera = SimpleNamespace(
        frames=0,
        stale=False,
        frozen=False,
        optics=dict(
            largura=640,
            altura=360,
            fx=425,
            fy=425,
            cx=319,
            cy=180,
            distorcao=[0] * 5,
            modelo="distortion.inverse_brown_conrady",
        ),
    )

    def telemetry():
        state.hand_time = clock.monotonic() - int(state.fingers_stuck)
        return state

    def latest():
        if not camera.frozen:
            camera.frames += 1
        depth = np.full((360, 640), 720, np.uint16)
        depth[10, 10] += camera.frames
        return Frame(
            rgb=np.full((480, 640, 3), 100, np.uint8),
            timestamp=clock.time() - int(camera.stale),
            received=clock.monotonic(),
            config=dict(
                zed=False, cabeca_realsense_como_zed=True, cabeca_realsense_enquadramento="largo"
            ),
            intrinsics=camera.optics,
            depth_png=base64.b64encode(cv2.imencode(".png", depth)[1]).decode(),
        )

    camera.latest = latest
    # This fake deliberately exposes neither motor methods nor stop channels.
    body = SimpleNamespace(telemetry=telemetry, armed=False, writable=False)
    return SimpleNamespace(
        backend="real", label="physical fixture", camera=camera, body=body, state=state, clock=clock
    )


def test_observe_arbitrary_start_external_gap_and_latched_stop(robot, tmp_path):
    witnessed = []

    def confirm(path, text):
        witnessed.append((path, text))
        if path == "/api/check-entry" and len(witnessed) == 3:
            robot.state.q[17] = 0.7  # operator supplied intermediate state

    port = hw.HardwareTasks(robot, tmp_path, None, confirm)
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
    path = hw.save_pickup_reference(robot, tmp_path)
    assert path.name == "01-pick_up_mug.json"
    robot.clock.sleep(48 * 3600)
    robot.state.q[30] = 0.02
    port = hw.HardwareTasks(robot, tmp_path, path, lambda *_: None)
    assert port.after == TASKS[0].id
    machine = Machine([TASKS[1]])
    machine.run(port, external=True)
    assert machine.status[TASKS[1].id] == "observed"


@pytest.mark.parametrize(
    "issue",
    ["stale", "frozen", "arm", "fingers", "waist", "imu", "moving", "nan", "optics", "hand_time"],
)
def test_resume_requires_fresh_stable_measurements_after_attestation(robot, tmp_path, issue):
    path = hw.save_pickup_reference(robot, tmp_path)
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
    port = hw.HardwareTasks(robot, tmp_path, path, lambda p, _: calls.append(p))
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

    port = hw.HardwareTasks(robot, tmp_path, None, confirm)
    with pytest.raises(Blocked, match="Repeated"):
        Machine([TASKS[6]]).run(port, external=True)
    assert not (tmp_path / "checkpoints").exists()


def test_reject_wrong_reference_device_task_and_writable_session(robot, tmp_path):
    reference = hw.save_pickup_reference(robot, tmp_path)

    def create():
        return hw.HardwareTasks(robot, tmp_path, reference, lambda *_: None)

    with pytest.raises(Blocked, match="preceding task"):
        Machine([TASKS[2]]).run(create(), external=True)
    robot.label = "different station"
    with pytest.raises(Blocked, match="station"):
        create()
    robot.label = "physical fixture"
    data = json.loads(reference.read_text())
    data["task"] = TASKS[2].id
    reference.write_text(json.dumps(data))
    with pytest.raises(Blocked, match="Damaged"):
        create()
    reference.write_text('{"format":"prometheus-mujoco-coffee/1"}')
    with pytest.raises(Blocked, match="physical"):
        create()
    robot.body.writable = True
    with pytest.raises(Blocked, match="read-only"):
        create()
    robot.state.panic = False
    with pytest.raises(Blocked, match="confirmed stop"):
        hw.save_pickup_reference(robot, tmp_path)
    robot.backend = "sim"
    with pytest.raises(Blocked, match="physical"):
        hw.save_pickup_reference(robot, tmp_path)


@pytest.mark.parametrize("declined", ["/api/check-entry", "/api/confirm-external"])
def test_operator_can_decline_either_attestation(robot, tmp_path, declined):
    port = hw.HardwareTasks(robot, tmp_path, None, lambda path, _: path != declined)
    with pytest.raises(Blocked, match="declined"):
        Machine([TASKS[8]]).run(port, external=True)
    assert not (tmp_path / "checkpoints").exists()
