import re
from pathlib import Path

import pytest
from pydantic_settings import SettingsError

from workflows_shared.settings import Settings


def write_conf(root: Path, name: str, text: str) -> None:
    file = root / "agents/conf" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def native(path: str) -> str:
    """A pattern for a path as error messages show it: with `\\` on Windows."""
    return re.escape(str(Path(path)))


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
    assert settings.langfuse_base_url == "https://us.cloud.langfuse.com"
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
    write_conf(tmp_path, "base/settings.yaml", "observability: {log_level: DEBUG}\n")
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
        "observability:\n",
        "observability: {log_level: null}",
        "observability: {}\nother_project: {anything: 1}",
    ],
)
def test_what_config_leaves_out_keeps_its_default(
    config: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    write_conf(tmp_path, "base/settings.yaml", config)

    assert Settings().log_level == "INFO"


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("observability: {log_levle: DEBUG}", "unknown settings.*observability.log_levle"),
        ("observability: {log_levle: null}", "unknown settings.*observability.log_levle"),
        ("observability: DEBUG", "unknown settings.*observability"),
        (
            "observabilty: {log_level: DEBUG}",
            f"missing sections in .*{native('agents/conf/base')}: observability",
        ),
        ("", f"missing sections in .*{native('agents/conf/base')}: observability"),
        ("- a list", "must contain a YAML mapping"),
        ("a: b: c", "invalid YAML"),
    ],
)
def test_mistakes_in_config_are_refused(
    config: str, message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    write_conf(tmp_path, "base/settings.yaml", config)

    with pytest.raises(SettingsError, match=message):
        Settings()


def test_local_wins_over_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for key in ("LOG_LEVEL", "MLFLOW_TRACKING_URI"):
        monkeypatch.delenv(key, raising=False)
    write_conf(
        tmp_path,
        "base/settings.yaml",
        "observability: {log_level: ERROR, mlflow_tracking_uri: http://shared}\n",
    )
    write_conf(tmp_path, "base/other/settings.yaml", "other: {a: 1}\n")
    write_conf(
        tmp_path, "local/settings.yaml", "observability: {log_level: DEBUG}\nother: {a: 2}\n"
    )
    settings = Settings()
    assert (settings.log_level, settings.mlflow_tracking_uri) == ("DEBUG", "http://shared")

    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    assert Settings().log_level == "WARNING"

    local = native("agents/conf/local")
    write_conf(tmp_path, "local/settings.yaml", "othr: {a: 2}\n")
    with pytest.raises(SettingsError, match=f"unknown sections in .*{local}: othr"):
        Settings()
    write_conf(tmp_path, "local/settings.yaml", "observability: {log_levle: DEBUG}\n")
    with pytest.raises(SettingsError, match=f"unknown settings in .*{local}"):
        Settings()


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        ("agent/policy.yaml", True),
        ("agent/campaigns/mine.yaml", True),
        (".gitkeep", True),
        ("setings.yaml", False),
        ("agent/polcy.yaml", False),
        ("agent/policy.yml", False),
        ("agnt/policy.yaml", False),
        ("agent/campaing/mine.yaml", False),
    ],
)
def test_local_files_need_a_place_in_base(
    name: str, allowed: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    write_conf(tmp_path, "base/settings.yaml", "observability:\n")
    write_conf(tmp_path, "base/agent/policy.yaml", "")
    write_conf(tmp_path, "base/agent/campaigns/v1.yaml", "")
    write_conf(tmp_path, f"local/{name}", "")

    if allowed:
        Settings()
    else:
        message = f"match nothing in .*{native('agents/conf/base')}: {native(name)}"
        with pytest.raises(SettingsError, match=message):
            Settings()


def test_two_files_cannot_define_the_same_section(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    write_conf(tmp_path, "base/settings.yaml", "observability: {log_level: DEBUG}\n")
    write_conf(tmp_path, "base/agent/settings.yaml", "observability: {log_level: ERROR}\n")

    with pytest.raises(SettingsError, match="repeats sections of another file: observability"):
        Settings()


def test_config_left_in_env_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LOG_LEVEL=DEBUG\n", encoding="utf-8")

    with pytest.raises(SettingsError, match=r"LOG_LEVEL \(now observability.log_level\)"):
        Settings()


def test_a_subfolder_reads_the_same_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class WithPath(Settings):
        output: Path = Path("data/out")

    for key in ("DATABASE_URL", "LOG_LEVEL", "OUTPUT"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text("DATABASE_URL=sqlite:///file.db\n", encoding="utf-8")
    write_conf(tmp_path, "base/settings.yaml", "observability: {log_level: ERROR}\n")
    write_conf(tmp_path, "local/settings.yaml", "observability: {log_level: DEBUG}\n")
    for folder in (tmp_path, tmp_path / "agents/conf", tmp_path / "some/where"):
        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(folder)
        settings = WithPath()
        assert (settings.database_url, settings.log_level) == ("sqlite:///file.db", "DEBUG")
        assert settings.output == tmp_path / "data/out"


def test_a_missing_conf_folder_can_be_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Strict(Settings):
        conf_required = True

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SettingsError, match="run this from inside the project"):
        Strict()
