"""`agents/conf/base/` and `.env.example` stay in step with the settings."""

import shutil
from pathlib import Path

import pytest
import yaml

from prospector.settings import ProspectorSettings
from workflows_shared.settings import config_keys, flatten

ROOT = Path(__file__).parents[3]


def test_the_base_settings_list_every_setting_and_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = config_keys(ProspectorSettings)
    config = {
        section: values
        for file in (ROOT / "agents/conf/base").rglob("settings.yaml")
        for section, values in yaml.safe_load(file.read_text(encoding="utf-8")).items()
    }
    assert set(flatten(config)) == set(keys)

    # A copy, so that the developer's own `conf/local/` and `.env` are not read.
    shutil.copytree(ROOT / "agents/conf/base", tmp_path / "agents/conf/base")
    monkeypatch.chdir(tmp_path)
    for variable in keys.values():
        monkeypatch.delenv(variable.upper(), raising=False)
    settings = ProspectorSettings()
    assert settings.model_profile == config["prospector"]["models"]["profile"]


def test_the_env_example_lists_every_secret_and_nothing_else() -> None:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    listed = {line.split("=")[0] for line in lines if line and not line.startswith("#")}
    variables = {
        str(field.validation_alias or name).upper()
        for name, field in ProspectorSettings.model_fields.items()
    }
    assert listed == variables - {name.upper() for name in config_keys(ProspectorSettings).values()}


def test_values_come_from_conf_unless_the_environment_sets_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PROSPECTOR_WEB_SEARCH")
    monkeypatch.delenv("PROSPECTOR_PRICING_REVIEW_DAYS", raising=False)
    # YAML reads this `off` as false.
    base = tmp_path / "agents/conf/base"
    base.mkdir(parents=True)
    (base / "settings.yaml").write_text(
        "observability:\nprospector:\n  models: {pricing_review_days: 30}\n"
        "  web_search: {provider: off}\n",
        encoding="utf-8",
    )
    settings = ProspectorSettings()
    assert (settings.pricing_review_days, settings.web_search) == (30, "off")

    monkeypatch.setenv("PROSPECTOR_PRICING_REVIEW_DAYS", "7")
    assert ProspectorSettings().pricing_review_days == 7
