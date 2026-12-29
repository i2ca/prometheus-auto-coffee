"""Run the configured vision model via the authenticated Codex CLI."""

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

MODEL = "gpt-6.3-astra"


def resolve_codex() -> str:
    """Prefer the standalone CLI, then check VS Code's native Linux bundle."""
    cli = shutil.which("codex")
    if cli:
        return os.path.abspath(cli)

    # A normal terminal does not inherit VS Code's extension-specific PATH.
    machine = platform.machine()
    arch = {"x86_64": "x64", "aarch64": "arm64"}.get(machine)
    if platform.system() == "Linux" and arch:
        extensions = Path.home() / ".vscode" / "extensions"
        installed = {}
        for folder in extensions.glob(f"openai.chatgpt-*-linux-{arch}"):
            match = re.fullmatch(rf"openai\.chatgpt-(\d+(?:\.\d+)*)-linux-{arch}", folder.name)
            binary = folder / "bin" / f"linux-{machine}" / "codex"
            if match and binary.is_file() and os.access(binary, os.X_OK):
                installed[tuple(map(int, match[1].split(".")))] = binary
        if installed:
            return str(installed[max(installed)])
    raise FileNotFoundError(
        "Codex CLI was not found on PATH or in the OpenAI VS Code extension. "
        "Install Codex CLI and run 'codex login'. Use './prometheus verify' for offline evidence."
    )


def _interruptible(args, cancelled):
    """Run the model request in its own process group."""
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        deadline = time.monotonic() + 150
        try:
            while not cancelled.is_set():
                try:
                    out, err = proc.communicate(timeout=0.2)
                    return subprocess.CompletedProcess(args, proc.returncode, out, err)
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise
            raise RuntimeError("Model request cancelled")
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def codex(cli, image, prompt, schema, *, cancelled=None):
    args = [
        cli,
        "exec",
        "--no-subagents",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-m",
        MODEL,
        "-c",
        'model_reasoning_effort="medium"',
        "--output-schema",
        str(schema.resolve()),
        "--image",
        str(image.resolve()),
        "--",
        prompt,
    ]
    if cancelled is None:
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=150)
    else:
        if cancelled.is_set():
            raise RuntimeError("Model request cancelled")
        result = _interruptible(args, cancelled)
    if result.returncode:
        raise RuntimeError(f"Codex failed ({result.returncode})\n{result.stderr[-700:]}")
    model = re.search(r"^model: (\S+)", result.stderr, re.MULTILINE)
    if not model or model.group(1) != MODEL:
        raise RuntimeError("Codex did not confirm the requested model for this run.")
    return json.loads(result.stdout)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
