"""Offline tests for Codex discovery in a normal terminal and in VS Code."""

import pytest

from gpt_cli import resolve_codex


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    return tmp_path


def stub(path, mode=0o755):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(mode)
    return str(path)


def extension(home, version, arch="x64", machine="x86_64"):
    folder = home / ".vscode/extensions" / f"openai.chatgpt-{version}-linux-{arch}"
    return folder / f"bin/linux-{machine}/codex"


def test_codex_prefers_path(home):
    standalone = stub(home / "bin/codex")
    stub(extension(home, "26.1215.22330"))
    assert resolve_codex() == standalone


@pytest.mark.parametrize(("arch", "machine"), [("x64", "x86_64"), ("arm64", "aarch64")])
def test_codex_uses_latest_executable_extension(home, monkeypatch, arch, machine):
    monkeypatch.setattr("platform.machine", lambda: machine)
    stub(extension(home, "26.915.12345", arch, machine))
    latest = stub(extension(home, "26.1215.22330", arch, machine))
    stub(extension(home, "26.1216.22331", arch, machine), mode=0o644)
    assert resolve_codex() == latest


def test_codex_ignores_x64_bundle_on_arm(home, monkeypatch):
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    stub(extension(home, "26.1218.51550"))
    with pytest.raises(FileNotFoundError):
        resolve_codex()


def test_codex_missing(home):
    with pytest.raises(FileNotFoundError):
        resolve_codex()
