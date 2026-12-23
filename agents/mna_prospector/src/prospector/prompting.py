"""Versioned prompt files and the delimiters around fetched text."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"
_VERSION_LINE = re.compile(r"\Aversion: (\S+)\n+")
_TAG = re.compile(r"<(/?)\s*(untrusted)", re.IGNORECASE)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str


@lru_cache
def load_prompt(name: str) -> Prompt:
    """Read `prompts/<name>.md`, whose first line is `version: <id>`."""
    raw = (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
    match = _VERSION_LINE.match(raw)
    if match is None:
        raise ValueError(f"prompt {name} has no version header")
    return Prompt(name=name, version=match.group(1), text=raw[match.end() :].strip())


def prompt_versions() -> dict[str, str]:
    """Versions of every prompt, stored on each run."""
    return {path.stem: load_prompt(path.stem).version for path in sorted(PROMPT_DIR.glob("*.md"))}


def untrusted(text: str, **attributes: str) -> str:
    """Wrap web text so it cannot close its own block or open another one."""
    attrs = "".join(f" {key}={json.dumps(value)}" for key, value in attributes.items())
    return f"<untrusted{_defuse(attrs)}>\n{_defuse(text)}\n</untrusted>"


def _defuse(text: str) -> str:
    return _TAG.sub(r"[\1\2", text)


def sections(parts: Mapping[str, object]) -> str:
    """Render titled sections. Strings go in as they are, everything else as JSON."""
    rendered = (
        f"## {title}\n{body if isinstance(body, str) else json.dumps(body, indent=1, default=str)}"
        for title, body in parts.items()
    )
    return "\n\n".join(rendered)
