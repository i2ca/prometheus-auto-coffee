"""Load Astra instructions from the checkout, independent of the working directory."""

import json
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().with_name("prompts")


def load_phrases(name: str) -> dict[str, str]:
    """Read the selectable phrases used by a prompt."""
    return json.loads((PROMPT_DIR / f"{name}.json").read_text(encoding="utf-8"))


def render_prompt(name: str, **values) -> str:
    """Require all expected inputs, including those accidentally removed during editing."""
    path = PROMPT_DIR / f"{name}.txt"
    template = Template(path.read_text(encoding="utf-8").removesuffix("\n"))
    if not template.is_valid():
        raise ValueError(f"Invalid placeholder in {path.name}")
    fields = set(template.get_identifiers())
    if fields != values.keys():
        raise ValueError(
            f"Mismatched placeholders in {path.name}: {sorted(fields ^ values.keys())}"
        )
    return template.substitute(values)
