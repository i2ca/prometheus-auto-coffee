"""Offline tests for Codex discovery in a normal terminal and in VS Code."""

import pytest

from policy import resolve_codex


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    return tmp_path


def stub(path, mode=0o755):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(mode)
    return str(path)


def extension(home, version):
    folder = home / ".vscode/extensions" / f"openai.chatgpt-{version}-linux-x64"
    return folder / "bin/linux-x86_64/codex"


def test_codex_prefers_path(home):
    standalone = stub(home / "bin/codex")
    stub(extension(home, "26.1215.22330"))
    assert resolve_codex() == standalone


def test_codex_uses_latest_executable_extension(home):
    stub(extension(home, "26.915.12345"))
    latest = stub(extension(home, "26.1215.22330"))
    stub(extension(home, "26.1216.22331"), mode=0o644)
    assert resolve_codex() == latest


def test_codex_missing(home):
    with pytest.raises(FileNotFoundError):
        resolve_codex()
