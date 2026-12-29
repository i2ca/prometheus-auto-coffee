"""Offline right-arm tests. No sockets, hardware, model calls or real-time sleeps."""

import json
from dataclasses import replace

import numpy as np
import pytest

import real_motion as motion
from pickup_primitives import parse_pickup
from real_bridge import ARM_SPEED, HAND_SPEED, State
from real_motion import DEX, RIGHT, BenchSetup, MugPlan, maintain_target, run_trial


def measured_start():
    q = np.zeros(43)
    q[15:22] = motion.INITIAL_LEFT
    q[RIGHT] = motion.INITIAL_RIGHT
    q[RIGHT.start] += 0.01  # measured pose differs from the nominal initial pose
    return State(
        q=q,
        dq=np.zeros(43),
        mode="loco",
        mode_machine=5,
        panic=False,
        gpio_ok=True,
        reason="",
        rpy=np.zeros(3),
        temperature=35,
        pressure=np.full((9, 12), 101000.0),
        hand_time=0.0,
    )


@pytest.fixture(scope="module")
def plan(wide_mug_reply):
    # The independent fixture is for 70 mm. Widen the approach by 5 mm
    # for the 80 mm synthetic mug in these trajectory tests.
    for cmd in wide_mug_reply["commands"][:3]:
        cmd["args"][1] -= 5
    commands = parse_pickup(wide_mug_reply["commands"], 0.08)
    # This is test geometry and synthetic pressure, not a hardware calibration.
    return MugPlan(measured_start(), (0.310, -0.170), BenchSetup(0, 0.09, 0.08, 2.0), primitives=commands)


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeBridge:
    """Track targets perfectly and inject pressure when the fingers close."""

    def __init__(self, clock):
        self.clock = clock
        self.state = measured_start()
        self.armed = False
        self.sent = []
        self.reports = []
        self.issue = None

    def read(self):
        return self.state

    def arm(self):
        assert not self.armed
        self.armed = True
        return self.state

    def send(self, arm, hand, *, gravity):
        assert self.armed and arm.shape == hand.shape == (7,)
        assert gravity.shape == (14,) and np.isfinite(gravity).all()
        assert gravity[5] == 0
        self.sent.append((self.clock.now, np.r_[arm, hand]))
        q = self.state.q.copy()
        q[RIGHT], q[DEX] = arm, hand
        pressure = np.full((9, 12), 101000.0)
        stamp = self.clock.now
        if self.issue == "base":
            q[12] = 0.05
        if self.issue == "early":
            pressure[1, 0] += 3000
        if hand[3] > 0.7:
            if self.issue != "empty":
                pressure[1, 0] += 3000
            if self.issue not in {"empty", "thumb only"}:
                pressure[5, 0] += 3000
            if self.issue == "frozen":
                stamp = self.state.hand_time
            if self.issue == "lost":
                pressure = None
        self.state = replace(self.state, q=q, pressure=pressure, hand_time=stamp)
        return self.state

    def report(self, **info):
        self.reports.append(info)


@pytest.fixture
def bridge(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(motion, "time", clock)

    def no_step(*args):
        pytest.fail("A hardware trial must not use simulated dynamics")

    monkeypatch.setattr(motion.mj, "mj_step", no_step)
    return FakeBridge(clock)


def test_measured_start_slew_and_raised_hold(plan, bridge, monkeypatch):
    run_trial(plan, bridge, lambda: None, bridge.report)
    stamps, targets = zip(*bridge.sent)
    assert bridge.armed and bridge.reports[-1]["progress"] == pytest.approx(1)
    np.testing.assert_allclose(targets[0], plan.start.q[29:43])
    delta = np.abs(np.diff(targets, axis=0))
    max_change = np.diff(stamps)[:, None] * np.repeat([ARM_SPEED, HAND_SPEED], 7)
    assert np.all(delta <= max_change + 1e-8)
    assert [s.kind for s in plan.segments] == [
        "reach",
        "reach",
        "reach",
        "close",
        "lift",
        "hold",
    ]
    close, lift, hold = plan.segments[-3:]
    assert hold.duration == pytest.approx(1.0)
    assert stamps[-1] <= plan.duration + 0.3
    np.testing.assert_allclose(targets[-1], lift.samples[-1])
    np.testing.assert_allclose(targets[-1][7:], close.samples[-1, 7:])
    np.testing.assert_allclose(hold.samples, np.tile(lift.samples[-1], (2, 1)))
    # The supplied camera center is different from the default simulated mug.
    # Check the wrist in the pelvis frame against the calibrated offset.
    monkeypatch.setattr(plan.model, "q", plan.model.q.copy())
    for segment, z in ((close, 0.057), (lift, 0.112), (hold, 0.112)):
        plan.model.q[29:43] = segment.samples[-1]
        wrist, _ = plan.model.pose("right")
        relative = wrist - plan.model.m.body("pelvis").pos
        np.testing.assert_allclose(relative, [0.200, -0.228, z], atol=0.001)
    assert any(x["contact_kpa"] == [3.0, 3.0] for x in bridge.reports)


def test_continuous_hold_keeps_command_and_pressure_at_servo_rate(plan, bridge):
    baseline = run_trial(plan, bridge, lambda: None, bridge.report)
    start = len(bridge.sent)
    # The grasped object obstructs the finger, so the measured angle differs
    # from the approved closing target. Replacing the latter would lose grip.
    bridge.state.q[DEX.start + 3] -= 0.06
    bridge.state.pressure[1, 0] += 500
    cycles = 250

    def guard():
        if len(bridge.sent) >= start + cycles:
            raise InterruptedError("Operator stop")

    with pytest.raises(InterruptedError, match="Operator stop"):
        maintain_target(plan, bridge, guard, bridge.report, baseline)
    assert bridge.armed and len(bridge.sent) == start + cycles
    stamps, targets = zip(*bridge.sent[start - 1:])
    np.testing.assert_allclose(np.diff(stamps), motion.PERIOD)
    np.testing.assert_array_equal(targets[1:], np.tile(targets[0], (cycles, 1)))
    assert bridge.reports[start] == {"contact_kpa": [3.5, 3.0]}
    assert bridge.reports[-1] == {"contact_kpa": [3.0, 3.0]}


@pytest.mark.parametrize(
    "issue, reason",
    [("thumb only", "contact"), ("lost", "pressure"), ("base", "waist")],
)
def test_continuous_hold_rejects_next_sample_before_sending(plan, bridge, issue, reason):
    baseline = run_trial(plan, bridge, lambda: None, bridge.report)
    start = len(bridge.sent)
    bridge.issue = issue

    def guard():
        assert len(bridge.sent) <= start + 1

    with pytest.raises(RuntimeError, match=reason):
        maintain_target(plan, bridge, guard, bridge.report, baseline)
    assert len(bridge.sent) == start + 1


def test_continuous_hold_rechecks_guard_after_computing_gravity(plan, bridge, monkeypatch):
    baseline = run_trial(plan, bridge, lambda: None, bridge.report)
    start = len(bridge.sent)
    gravity = plan.gravity
    stopped = False

    def interrupted(state, target):
        nonlocal stopped
        stopped = True
        return gravity(state, target)

    def guard():
        if stopped:
            raise InterruptedError("Heartbeat expired")

    monkeypatch.setattr(plan, "gravity", interrupted)
    with pytest.raises(InterruptedError, match="Heartbeat expired"):
        maintain_target(plan, bridge, guard, bridge.report, baseline)
    assert len(bridge.sent) == start


def test_continuous_hold_never_arms(plan, bridge):
    with pytest.raises(RuntimeError, match="live final hold"):
        maintain_target(plan, bridge, lambda: None, bridge.report, None)
    assert not bridge.armed and not bridge.sent


@pytest.mark.parametrize("issue", ["empty", "thumb only", "frozen", "lost"])
def test_no_lift_without_sustained_opposed_tactile_feedback(plan, bridge, issue):
    bridge.issue = issue
    with pytest.raises(RuntimeError, match="pressure|contact"):
        run_trial(plan, bridge, lambda: None, bridge.report)
    assert bridge.armed
    assert plan.segments[-2].label not in [r["step"] for r in bridge.reports]
    np.testing.assert_allclose(bridge.sent[-1][1][:7], plan.segments[3].samples[0, :7])


@pytest.mark.parametrize("segment, issue", [(1, "early"), (4, "thumb only"), (5, "thumb only")])
def test_unexpected_touch_and_loss_of_grip_stop_immediately(plan, bridge, segment, issue):
    def report(**info):
        bridge.report(**info)
        if info["step"] == plan.segments[segment].label:
            bridge.issue = issue

    with pytest.raises(RuntimeError, match="contact"):
        run_trial(plan, bridge, lambda: None, report)
    assert bridge.reports[-1]["step"] == plan.segments[segment].label
    assert len(bridge.sent) == len(bridge.reports)


def test_deadman_release_stops_before_next_target(plan, bridge):
    def guard():
        if len(bridge.sent) == 5:
            raise RuntimeError("Deadman released")

    with pytest.raises(RuntimeError, match="Deadman released"):
        run_trial(plan, bridge, guard, bridge.report)
    assert len(bridge.sent) == 5


def test_base_motion_stops_run(plan, bridge):
    bridge.issue = "base"
    with pytest.raises(RuntimeError, match="Base or waist moved during pickup") as error:
        run_trial(plan, bridge, lambda: None, bridge.report)
    assert "limits.motion.waist_drift_rad | waist yaw (SDK 12)" in str(error.value)
    assert "drift 0.050000 rad > 0.035 rad" in str(error.value)
    assert "excess 0.015 rad" in str(error.value)
    assert len(bridge.sent) == 1


def test_clearance_stop_reports_the_active_step_before_another_send(plan, bridge, monkeypatch):
    original = plan.check_geometry
    count_at_failure = None

    def measured(q, clearance):
        nonlocal count_at_failure
        if bridge.reports and bridge.reports[-1]["step"] == plan.segments[2].label:
            count_at_failure = len(bridge.sent)
            raise motion.ClearanceError("Insufficient clearance between two links.")
        original(q, clearance)

    monkeypatch.setattr(plan, "check_geometry", measured)
    with pytest.raises(motion.ClearanceError) as rejected:
        run_trial(plan, bridge, lambda: None, bridge.report)
    assert "Pickup step 3/6 (Position the fingers around the mug)" in str(rejected.value)
    assert "s into segment.\nInsufficient clearance" in str(rejected.value)
    assert len(bridge.sent) == count_at_failure


@pytest.mark.parametrize("issue", ["moved", "pressure missing", "closed", "waist", "moving"])
def test_no_arming_after_pose_change_or_missing_feedback(plan, bridge, issue):
    if issue == "moved":
        bridge.state.q[RIGHT.start] += 0.05
    if issue == "pressure missing":
        bridge.state = replace(bridge.state, pressure=None)
    if issue == "closed":
        bridge.state.q[DEX.stop - 1] = 1.0
    if issue == "waist":
        bridge.state.q[13] = 0.2
    if issue == "moving":
        bridge.state.dq[RIGHT.start] = 0.4
    with pytest.raises(RuntimeError):
        run_trial(plan, bridge, lambda: None, bridge.report)
    assert not bridge.armed and not bridge.sent


@pytest.mark.parametrize("xy", [(0.25, -0.19), (0.32, -0.10)])
def test_reachable_mug_outside_former_placement_area(plan, xy):
    trial = MugPlan(plan.start, xy, plan.bench, primitives=plan.primitives)
    np.testing.assert_allclose(trial.table_point[:2], xy)
    assert trial.segments[-1].kind == "hold"


@pytest.mark.parametrize("xy", [(float("nan"), -0.2), (0.3, float("inf")), (0.3,)])
def test_reject_bad_camera_target(plan, xy):
    with pytest.raises(ValueError, match="two finite coordinates"):
        MugPlan(plan.start, xy, plan.bench, primitives=plan.primitives)


def test_unreachable_mug_rejected_by_kinematics(plan):
    with pytest.raises(ValueError, match="Unreachable right wrist"):
        MugPlan(plan.start, (1.1, -0.2), plan.bench, primitives=plan.primitives)


def test_reject_unreachable_low_table(plan):
    with pytest.raises(ValueError, match="Unreachable"):
        MugPlan(plan.start, (0.330, -0.190), BenchSetup(-0.065, 0.089, 0.08, 2), primitives=plan.primitives)


def test_nearer_mug_on_low_table_respects_slew_limits(plan):
    trial = MugPlan(plan.start, (0.270, -0.140), BenchSetup(-0.065, 0.089, 0.08, 2), primitives=plan.primitives)
    assert trial.duration <= 45
    for segment in trial.segments[:3]:
        assert np.all(np.diff(segment.times) > 0)
        samples = [segment.at(t / segment.duration) for t in segment.times]
        np.testing.assert_allclose(samples, segment.samples, atol=1e-10)
        speeds = np.abs(np.diff(samples, axis=0)) / np.diff(segment.times)[:, None]
        assert np.all(speeds <= np.repeat([0.19, 0.75], 7) + 1e-8)


def test_table_clearance_checked_again_from_measured_pose(plan):
    m, d = plan.model.m, plan.model.d
    q = plan.start.q.copy()
    q[29:43] = plan.segments[3].samples[-1]
    plan.check_geometry(q, 0.012)
    top = d.geom("tampo").xpos[2] + m.geom("tampo").size[2]
    assert top == pytest.approx(m.body("pelvis").pos[2] + plan.bench.table_z_m)
    q[13] += 0.03  # a small roll moves the hand closer to the table
    with pytest.raises(ValueError, match="table clearance"):
        plan.check_geometry(q, 0.007)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("tilt, blocked", [(0.070, False), (-0.075, False), (0.0751, True), (-0.076, True)])
def test_pickup_base_tilt_limit(axis, tilt, blocked):
    state = measured_start()
    state.q[RIGHT] = motion.INITIAL_RIGHT
    state.rpy[axis] = tilt
    issues = motion.start_pose_issues(state, initial_pose=True)
    assert any("base tilt" in issue for issue in issues) == blocked


def test_shadow_measured_start_and_contact_candidate(tmp_path, bridge, plan):
    start = measured_start()
    start.q[20] += 0.3
    assert not motion.start_pose_issues(start, shadow=True)
    motion.check_pose(start, initial_pose=True, check_support=True)  # Passive SDK joint 20
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(dict(table_z_m=0, mug_height_m=0.09, mug_diameter_m=0.08,
                                    contact_kpa=None, shadow_contact_kpa=2.0)))
    with pytest.raises(ValueError):
        BenchSetup.load(path)
    bench = BenchSetup.load(path, observation=True)
    preview = MugPlan(start, (0.310, -0.170), bench, shadow=True, primitives=plan.primitives)
    np.testing.assert_array_equal(preview.model.q[15:22], start.q[15:22])
    with pytest.raises(RuntimeError, match="Shadow"):
        run_trial(preview, bridge, lambda: None, bridge.report)
    assert not bridge.armed and not bridge.sent


def test_require_measured_bench_values(tmp_path, plan):
    path = tmp_path / "bench.json"
    valid = vars(plan.bench)
    path.write_text(json.dumps(valid))
    assert BenchSetup.load(path) == plan.bench
    for key, value in (
        ("table_z_m", 0.785),
        ("contact_kpa", False),
        ("contact_kpa", 0),
        ("mug_diameter_m", 80),
        ("mug_height_m", float("nan")),
    ):
        path.write_text(json.dumps({**valid, key: value}))
        with pytest.raises(ValueError):
            BenchSetup.load(path)


def test_no_closure_while_waiting_for_astra(plan, bridge, tmp_path):
    calls = []
    trace = motion.MotionTrace()

    def guide(state, request, closing):
        if request:
            calls.append(state.q)
        if closing:
            raise RuntimeError("Missing decision")

    with pytest.raises(RuntimeError, match="Missing decision"):
        run_trial(plan, bridge, lambda: None, bridge.report, guide=guide, trace=trace)
    assert len(calls) == 1
    trace.save(tmp_path / "motion.npz")
    with np.load(tmp_path / "motion.npz", allow_pickle=False) as recorded:
        assert len(recorded["phase"]) == len(bridge.sent)
        assert set(recorded["phase"]) == {"reach"}
        assert recorded["q_rad"].shape == (len(bridge.sent), 43)
        assert np.all(np.diff(recorded["elapsed_s"]) > 0)
        np.testing.assert_allclose(recorded["requested_right_rad"], [q for _,q in bridge.sent])


def test_no_local_fallback_or_scene_access(plan):
    with pytest.raises(ValueError, match="primitives"):
        MugPlan(plan.start, (0.310, -0.170), plan.bench)
    assert not hasattr(plan.model, "step")
    for name in ("copo", "coador", "chaleira"):
        with pytest.raises(KeyError):
            plan.model.m.body(name)
