"""Device selection and profile precedence, without opening cameras or actuator ports."""

import subprocess
from pathlib import Path

import pytest
import yaml

import launcher
import real
from cli_config import DEFAULT_FILE, DEFAULTS, load, resolve
from task_machine import KEYS

CLI = Path(__file__).resolve().with_name("prometheus")


def launch(cwd, *args, success=True):
    result = subprocess.run([CLI, *args], cwd=cwd, capture_output=True, text=True, timeout=15)
    if success:
        assert result.returncode == 0, result.stderr
        return result.stdout
    assert result.returncode == 2 and "Traceback" not in result.stderr
    return result.stderr


def test_repository_defaults_apply_from_another_directory(tmp_path):
    assert load(DEFAULT_FILE) == DEFAULTS
    (tmp_path / "config.yaml").write_text("port: 7777")
    shown = yaml.safe_load(launch(tmp_path, "--show-config"))
    assert shown == DEFAULTS and list(shown["tasks"]) == list(KEYS)
    assert "command" not in shown and "real" not in shown["pickup"]


@pytest.fixture
def profile(tmp_path):
    path = tmp_path / "sim trial.yaml"
    path.write_text("""execute: true
video: true
port: 8123
tasks:
  wait_for_boil: true
  place_mug_under_filter: true
  turn_on_kettle: false
scene:
  cup: [0.310, -0.170]
pickup:
  guide: true
  review: true
""")
    return path


def test_overrides_and_no_file_mutation(profile):
    before = profile.read_bytes()
    shown = launch(
        profile.parent,
        "--config",
        profile.name,
        "--no-video",
        "--headless",
        "--cup",
        ".32",
        "-.18",
        "--show-config",
    )
    opts = yaml.safe_load(shown)
    assert opts["execute"] and opts["pickup"]["guide"] and opts["pickup"]["review"]
    assert opts["scene"]["cup"] == [0.32, -0.18] and opts["port"] == 8123
    assert not opts["video"] and not opts["open-browser"]
    opts = yaml.safe_load(
        launch(
            profile.parent,
            "coffee",
            f"--config={profile.name}",
            "--no-execute",
            "--no-cup",
            "--port=0",
            "--show-config",
        )
    )
    assert opts["scene"]["cup"] is None and opts["port"] == 0 and opts["video"]
    assert not opts["execute"] and not any(opts["pickup"].values())
    assert profile.read_bytes() == before


@pytest.mark.parametrize("flag", ["--real_robot", "--real-robot"])
def test_same_profile_selects_one_device_for_all_tasks(profile, flag):
    args = ["--config", profile, "--show-config"]
    sim = yaml.safe_load(launch(profile.parent, *args))
    physical = yaml.safe_load(launch(profile.parent, flag, "true", *args))
    assert physical == sim | {"real_robot": True}
    assert [task.id for task in launcher.selection(sim)] == [KEYS[1], KEYS[3]]
    text = launch(profile.parent, "--config", profile, flag + "=true", "--list-stages")
    assert "Physical Prometheus" in text and "MuJoCo" not in text
    assert text.index(KEYS[1]) < text.index(KEYS[3]) and "external observation" in text
    assert "MuJoCo" in launch(profile.parent, flag, "false", "--list-stages")


def test_device_specific_profiles_never_cross_the_adapter_boundary(profile):
    for physical in (True, False):
        opts = resolve("pickup", load(profile), ["--real_robot", str(physical), "--list-stages"])
        args = real.parse(launcher.station_args(opts, pickup=True))
        assert args.real == physical and args.sim != physical
        assert args.execute and args.review and args.guide and args.port == 8123
        assert args.cup == (None if physical else [0.310, -0.170])
    opts = resolve(
        "pickup",
        load(profile) | {"robot-host": "192.0.2.1", "bench": "private.json"},
        ["--sim", "--no-execute"],
    )
    assert all(
        "private" not in v and "192.0.2.1" not in v
        for v in launcher.station_args(opts, pickup=True)
    )


def test_fresh_start_selection_and_skipping(profile):
    data = resolve("coffee", load(profile), ["--start-at", "3"])
    assert [t.id for t in launcher.selection(data)] == ["wait_for_boil"]
    data = resolve("coffee", load(profile), ["--only-task", "pick-up-coffee"])
    assert [t.number for t in launcher.selection(data)] == [8]
    data = resolve("coffee", load(profile), ["--no-place-mug-under-filter", "--turn-on-kettle"])
    assert [t.number for t in launcher.selection(data)] == [3, 4]
    profile.write_text("tasks: {}")
    assert "No tasks selected" in launch(profile.parent, "--config", profile, "--execute")


@pytest.mark.parametrize(
    "entry",
    [
        "vidoe: true",
        "execute: false\nexecute: true",
        "tasks: {}\ntasks: {}",
        "real_robot: 'false'",
        "real_robot: on",
        "execute: yes",
        "scene: {cup: [false, 0.1]}",
        "port: true",
        "scene: {cup: [0.33, .nan]}",
        "tasks: {pour_water: 1}",
        "tasks: {boil: true}",
        "command: watch",
        "pickup: {real: true}",
        "pickup: {stages: 1}",
        "through: 2",
        "pickup: [",
    ],
)
def test_invalid_file_never_falls_back_to_defaults(tmp_path, entry):
    path = tmp_path / "invalid.yaml"
    path.write_text(entry)
    error = launch(tmp_path, "--config", path, "--show-config", success=False)
    assert path.name in error


@pytest.mark.parametrize(
    "args",
    [
        ("pickup", "--sim", "--real_robot", "true"),
        ("pickup", "--open-browser", "--headless"),
        ("head", "--dashboard-demo", "--real"),
        ("--only-task", "0"),
        ("--start-at", "ten"),
        ("pickup-check", "--enable-poses"),
        ("--real_robot", "yes"),
        ("--only-task", "2", "--pour-water"),
    ],
)
def test_explicit_conflicts_or_unsupported_options_fail(tmp_path, args):
    launch(tmp_path, *args, "--show-config", success=False)


def test_no_yaml_can_open_hardware_without_opt_in(profile, monkeypatch):
    profile.write_text("real_robot: true\nexecute: true")
    monkeypatch.setattr(launcher, "script", lambda *a: pytest.fail("Unexpected dispatch"))
    monkeypatch.setattr(launcher, "show", lambda *a: pytest.fail("Unexpected dispatch"))
    for cmd in ("pickup", "dex3", "coffee", "locate"):
        with pytest.raises(SystemExit):
            launcher.main([cmd, "--config", str(profile)])


def test_no_real_fallback_to_sim_when_selected(profile):
    for command in ("local", "gpt", "head", "coffee"):
        out = launch(profile.parent, command, "--real_robot=true", "--list-stages")
        assert "Physical Prometheus" in out and "MuJoCo" not in out


def test_missing_profile_and_repeated_selector(tmp_path):
    assert "missing.yaml" in launch(
        tmp_path, "--config", "missing.yaml", "--show-config", success=False
    )
    launch(
        tmp_path, "--config", DEFAULT_FILE, "--config", DEFAULT_FILE, "--show-config", success=False
    )


def test_paths_cannot_inject_flags():
    assert launcher.flags({"bench": "--replace"}) == ["--bench=--replace"]


def test_saved_preview_is_a_reusable_profile(tmp_path, profile):
    preview = launch(tmp_path, "--config", profile, "--no-guide", "--port", "8101", "--show-config")
    new_file = tmp_path / "other.yaml"
    new_file.write_text(preview)
    assert launch(tmp_path, "--config", new_file, "--show-config") == preview


def test_pose_preparation_cannot_override_a_later_start(tmp_path):
    error = launch(
        tmp_path,
        "--real_robot",
        "true",
        "--enable-poses",
        "--start-at",
        "2",
        "--list-stages",
        success=False,
    )
    assert "Pose preparation requires task 1" in error


def test_primitive_manifests_and_allowlists(tmp_path):
    import json

    def manifest(*args):
        return json.loads(launch(tmp_path, *args, "--list-primitives"))

    session = manifest()
    assert session["device"] == "MuJoCo"
    assert list(session["operations"]) == ["pose", "shift", "hand", "pivot", "hold", "wait_until"]
    assert session["operations"]["wait_until"]["frames"] == ["boiled", "drained"]
    hardware = manifest("--real_robot", "true")
    assert hardware["device"] == "Prometheus"
    assert hardware["operations"] == manifest("pickup")["operations"]
    assert set(hardware["operations"]) == {"pose", "hand", "shift", "hold"}
    assert set(manifest("--primitives", "shift,hold")["operations"]) == {"shift", "hold"}
    args = ["--show-config", "--no-examples", "--max-decisions", "6", "--primitives", "shift,hold"]
    opts = yaml.safe_load(launch(tmp_path, *args))
    assert (
        opts["primitives"] == ["shift", "hold"]
        and opts["max-decisions"] == 6
        and not opts["examples"]
    )


@pytest.mark.parametrize(
    "args",
    [
        ("--primitives", "move_joint"),
        ("--primitives", "shift,shift"),
        ("--max-decisions", "99"),
        ("--simulator", "isaac"),
        ("--max-decisions", "1"),
    ],
)
def test_invalid_motion_profile_fails_offline(tmp_path, args):
    launch(tmp_path, *args, "--list-primitives", success=False)
