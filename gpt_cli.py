"""Run the configured vision model via the authenticated Codex CLI."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MODEL = "gpt-6.3-astra"


def resolve_codex() -> str:
    """Prefer the standalone CLI, then check VS Code's bundled Linux x64 CLI."""
    cli = shutil.which("codex")
    if cli:
        return os.path.abspath(cli)

    # A normal terminal does not inherit VS Code's extension-specific PATH.
    extensions = Path.home() / ".vscode" / "extensions"
    installed = {}
    for folder in extensions.glob("openai.chatgpt-*-linux-x64"):
        match = re.fullmatch(r"openai\.chatgpt-(\d+(?:\.\d+)*)-linux-x64", folder.name)
        binary = folder / "bin" / "linux-x86_64" / "codex"
        if match and binary.is_file() and os.access(binary, os.X_OK):
            installed[tuple(map(int, match[1].split(".")))] = binary
    if installed:
        return str(installed[max(installed)])
    raise FileNotFoundError(
        "Codex CLI was not found on PATH or in the OpenAI VS Code extension. "
        "Install Codex CLI and run 'codex login', or use './prometheus local' offline."
    )


def codex(cli, image, prompt, schema):
    result = subprocess.run(
        [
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
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=150,
    )
    if result.returncode:
        raise RuntimeError(f"Codex failed ({result.returncode})\n{result.stderr[-700:]}")
    model = re.search(r"^model: (\S+)", result.stderr, re.MULTILINE)
    if not model or model.group(1) != MODEL:
        raise RuntimeError("Codex did not confirm the requested model for this run.")
    return json.loads(result.stdout)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
