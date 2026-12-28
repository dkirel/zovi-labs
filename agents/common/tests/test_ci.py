"""CI has to know about every agent."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).parents[3]


def patterns(item: Any) -> set[str]:
    """The patterns of a filter. A YAML anchor puts a list inside another one."""
    return {item} if isinstance(item, str) else set().union(*map(patterns, item))


def test_ci_tests_every_agent() -> None:
    """Otherwise an agent is not tested, and nothing else would say so."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = {step.get("id"): step for step in workflow["jobs"]["changes"]["steps"]}
    root = yaml.safe_load(steps["filter"]["with"]["filters"])["root"]
    filters = yaml.safe_load(steps["agents"]["with"]["filters"])
    agents = {path.parent.name for path in ROOT.glob("agents/*/pyproject.toml")} - {"common"}
    assert filters.keys() == agents
    for name, items in filters.items():
        needed = {*root, "shared/**", "agents/common/**", "agents/conf/**", f"agents/{name}/**"}
        assert needed <= patterns(items), name
