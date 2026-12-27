from pathlib import Path

import pytest
from pydantic_settings import SettingsError

from workflows_shared.settings import Settings


def test_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in (
        "ANTHROPIC_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "MLFLOW_TRACKING_URI",
        "DATABASE_URL",
        "LOG_LEVEL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings()

    assert settings.anthropic_api_key is None
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_base_url == "https://cloud.langfuse.com"
    assert settings.mlflow_tracking_uri == "http://localhost:5000"
    assert settings.log_level == "INFO"


def test_reads_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    (tmp_path / ".env").write_text(
        "ANTHROPIC_API_KEY=test-key\nDATABASE_URL=sqlite:///local.db\n", encoding="utf-8"
    )

    settings = Settings()

    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "test-key"
    assert settings.database_url == "sqlite:///local.db"


def test_environment_overrides_both_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite:///file.db\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("observability: {log_level: DEBUG}\n", encoding="utf-8")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    settings = Settings()
    assert (settings.database_url, settings.log_level) == ("sqlite:///file.db", "DEBUG")

    monkeypatch.setenv("DATABASE_URL", "sqlite:///env.db")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    settings = Settings()
    assert (settings.database_url, settings.log_level) == ("sqlite:///env.db", "WARNING")


@pytest.mark.parametrize(
    "config",
    [
        "",
        "observability:\n",
        "observability: {log_level: null}",
        "other_project: {anything: 1}",
    ],
)
def test_what_config_leaves_out_keeps_its_default(
    config: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")

    assert Settings().log_level == "INFO"


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("observability: {log_levle: DEBUG}", "unknown settings.*observability.log_levle"),
        ("observability: {log_levle: null}", "unknown settings.*observability.log_levle"),
        ("observability: DEBUG", "unknown settings.*observability"),
        ("- a list", "must contain a YAML mapping"),
        ("a: b: c", "invalid YAML"),
    ],
)
def test_mistakes_in_config_are_refused(
    config: str, message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")

    with pytest.raises(SettingsError, match=message):
        Settings()


def test_config_left_in_env_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LOG_LEVEL=DEBUG\n", encoding="utf-8")

    with pytest.raises(SettingsError, match=r"LOG_LEVEL \(now observability.log_level\)"):
        Settings()
