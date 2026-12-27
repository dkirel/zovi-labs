"""Versioned prompt files and the delimiters around fetched text."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_VERSION_LINE = re.compile(r"\Aversion: (\S+)\n+")
_TAG = re.compile(r"<(/?)\s*(untrusted)", re.IGNORECASE)


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    text: str


class PromptLibrary:
    """The `prompts/` folder of one agent."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._loaded: dict[str, Prompt] = {}

    def load(self, name: str) -> Prompt:
        """Read `<name>.md`, whose first line is `version: <id>`. It is read only once."""
        if name not in self._loaded:
            raw = (self._folder / f"{name}.md").read_text(encoding="utf-8")
            match = _VERSION_LINE.match(raw)
            if match is None:
                raise ValueError(f"prompt {name} has no version header")
            self._loaded[name] = Prompt(name, match.group(1), raw[match.end() :].strip())
        return self._loaded[name]

    def versions(self) -> dict[str, str]:
        """Versions of every prompt, to store with a run."""
        return {
            path.stem: self.load(path.stem).version for path in sorted(self._folder.glob("*.md"))
        }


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
