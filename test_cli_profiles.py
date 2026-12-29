"""Profile and launcher regressions without a robot, browser or model call."""

import subprocess
from pathlib import Path

import pytest
import yaml

import real
from cli_config import DEFAULT_FILE, DEFAULTS, load, resolve
from launcher import invocation

CLI = Path(__file__).resolve().with_name("prometheus")


def launch(cwd, *args, success=True):
    result = subprocess.run([CLI, *args], cwd=cwd, capture_output=True, text=True, timeout=15)
    if success:
        assert result.returncode == 0, result.stderr
        return result.stdout
    assert result.returncode == 2 and "Traceback" not in result.stderr
    return result.stderr


def test_repository_defaults_apply_from_another_directory(tmp_path):
    assert load(DEFAULT_FILE) == ("watch", DEFAULTS)
    (tmp_path / "config.yaml").write_text("pickup: {port: 7777}")
    shown = yaml.safe_load(launch(tmp_path, "pickup", "--show-config"))
    assert shown == {"command": "pickup", "pickup": DEFAULTS["pickup"]}


@pytest.fixture
def profile(tmp_path):
    path = tmp_path / "sim trial.yaml"
    path.write_text("""command: pickup
pickup:
  execute: true
  guide: true
  review: true
  video: true
  cup: [0.310, -0.170]
  port: 8123
simulation:
  stages: [1, 2, 4, 5]
""")
    return path


def test_profile_path_and_explicit_overrides(profile):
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
    opts = yaml.safe_load(shown)["pickup"]
    assert opts["execute"] and opts["guide"] and opts["review"]
    assert opts["cup"] == [0.32, -0.18] and opts["port"] == 8123
    assert not opts["video"] and not opts["open-browser"]
    shown = launch(
        profile.parent,
        "pickup",
        f"--config={profile.name}",
        "--no-execute",
        "--no-cup",
        "--port=0",
        "--show-config",
    )
    opts = yaml.safe_load(shown)["pickup"]
    assert opts["cup"] is None and opts["port"] == 0 and opts["video"]
    assert not (opts["execute"] or opts["guide"] or opts["review"])
    assert profile.read_bytes() == before


def test_profile_delivers_same_pickup_arguments_to_controller(profile):
    command, data = load(profile)
    for flags in (["--list-stages"], ["--real", "--list-stages"]):
        script, *argv = invocation(command, resolve(command, data, flags))
        assert script == "real.py"
        args = real.parse(argv)
        assert args.pickup and args.list_stages and args.port == 8123
        if "--real" in flags:
            assert args.real and not args.sim and args.cup is None
            assert not (args.execute or args.guide or args.review or args.enable_poses)
        else:
            assert args.sim and args.execute and args.guide and args.review
            assert args.cup == [0.31, -0.17]


def test_stage_selection_replaces_yaml_peers(profile):
    flags = ("--config", profile.name, "--list-stages")
    assert "Human (simulated)" in launch(profile.parent, "head", *flags)
    assert "Robot stages   1,2\n" in launch(profile.parent, "local", *flags, "--through", "2")
    profile.write_text("simulation: {through: 1}")
    result = launch(profile.parent, "gpt", *flags, "--stages", "1", "2", "4", "5")
    assert "Robot stages   1,2,4,5" in result


@pytest.mark.parametrize(
    "args",
    [
        ("pickup", "--sim", "--real"),
        ("pickup", "--open-browser", "--headless"),
        ("head", "--dashboard-demo", "--real"),
        ("head", "--through", "2", "--stages", "1"),
        ("coffee", "--execute"),
        ("pickup-check", "--enable-poses"),
    ],
)
def test_explicit_conflicts_or_unsupported_options_fail(tmp_path, args):
    launch(tmp_path, *args, "--show-config", success=False)


@pytest.mark.parametrize(
    "entry",
    [
        "pickup: {vidoe: true}",
        "pickup: {execute: false, execute: true}",
        "pickup: {}\npickup: {}",
        "pickup: {real: 'false'}",
        "pickup: {real: on}",
        "pickup: {execute: yes}",
        "pickup: {cup: [false, 0.1]}",
        "pickup: {port: true}",
        "pickup: {cup: [0.33, .nan]}",
        "simulation: {stages: [1, true]}",
        "unknown: {}",
        "command: invalid",
        "pickup: [",
    ],
)
def test_invalid_file_never_falls_back_to_defaults(tmp_path, entry):
    path = tmp_path / "invalid.yaml"
    path.write_text(entry)
    error = launch(tmp_path, "--config", path, "--show-config", success=False)
    assert path.name in error


@pytest.mark.parametrize(
    ("args", "command"),
    [
        (("--dashboard-demo",), "dashboard-demo"),
        (("head", "--real"), "real"),
        (("gpt", "--dashboard-gpt"), "dashboard-gpt"),
    ],
)
def test_dashboard_aliases_use_dashboard_settings(tmp_path, args, command):
    (tmp_path / "web.yaml").write_text("dashboard: {port: 8155, open-browser: true}")
    shown = yaml.safe_load(launch(tmp_path, *args, "--config", "web.yaml", "--show-config"))
    assert shown["command"] == command
    assert shown["dashboard"]["port"] == 8155 and shown["dashboard"]["open-browser"]


def test_packaged_astra_demo_is_simulation_only(tmp_path):
    profile = DEFAULT_FILE.parent / "config/pickup-sim.yaml"
    command, data = load(profile)
    assert command == "pickup"
    opts = resolve(command, data, [])
    assert opts == resolve("pickup", {}, ["--sim", "--execute", "--guide", "--review", "--video"])
    assert "motion disabled" in launch(tmp_path, "--config", profile, "--real", "--list-stages")


def test_implicit_profile_cannot_silently_connect_to_hardware(tmp_path, monkeypatch):
    import launcher

    path = tmp_path / "config.yaml"
    path.write_text("command: pickup\npickup: {real: true}")
    monkeypatch.setattr(launcher, "DEFAULT_FILE", path)
    calls = []
    monkeypatch.setattr(launcher.os, "execv", lambda exe, argv: calls.append(argv))
    monkeypatch.setattr(launcher.os, "chdir", lambda path: None)
    with pytest.raises(SystemExit):
        launcher.main([])
    assert not calls
    launcher.main(["--config", str(path)])
    launcher.main(["pickup", "--real"])
    assert calls[0] == calls[1] and "--real" in calls[0] and "--execute" not in calls[0]
    launcher.main(["--sim"])
    assert "--sim" in calls[-1] and "--real" not in calls[-1]


def test_missing_profile_and_repeated_selector(tmp_path):
    assert "missing.yaml" in launch(
        tmp_path, "--config", "missing.yaml", "--show-config", success=False
    )
    launch(
        tmp_path, "--config", DEFAULT_FILE, "--config", DEFAULT_FILE, "--show-config", success=False
    )


def test_paths_cannot_inject_flags():
    opts = resolve("configure", {"configure": {"bench": "--replace"}}, [])
    args = invocation("configure", opts)
    assert "--bench=--replace" in args and "--replace" not in args


def test_saved_preview_is_a_reusable_profile(tmp_path, profile):
    preview = launch(tmp_path, "--config", profile, "--no-guide", "--port", "8101", "--show-config")
    new_file = tmp_path / "other.yaml"
    new_file.write_text(preview)
    assert launch(tmp_path, "--config", new_file, "--show-config") == preview
