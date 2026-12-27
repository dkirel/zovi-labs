"""CI has to know about every agent."""

from pathlib import Path

import yaml

ROOT = Path(__file__).parents[3]


def test_ci_tests_every_agent() -> None:
    """Without a path filter an agent is never tested, and nothing else would say so."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    [step] = [s for s in workflow["jobs"]["changes"]["steps"] if s.get("id") == "agents"]
    filters = yaml.safe_load(step["with"]["filters"])
    agents = {path.parent.name for path in ROOT.glob("agents/*/pyproject.toml")} - {"common"}
    assert filters.keys() == agents
    for name, patterns in filters.items():
        assert f"agents/{name}/**" in patterns
