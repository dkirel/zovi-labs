"""Which secrets are found in the settings, and how they are removed from a text."""

from __future__ import annotations

import json

import pytest

from agents_common.llm.redaction import make_redactor, secret_values
from agents_common.settings import AgentSettings


@pytest.mark.parametrize(
    ("url", "passwords"),
    [
        ("postgresql://user:secret@localhost:5432/zovi", {"secret"}),
        ("postgresql://user:p/w#1@localhost/zovi", {"p/w#1"}),
        ("postgresql://localhost/zovi?user=a&password=secret&sslmode=require", {"secret"}),
        ("postgresql://user@localhost:5432/zovi", set()),
        ("sqlite:///app.db", set()),
    ],
)
def test_passwords_in_urls_are_secrets(
    url: str, passwords: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("DATABASE_URL", url)
    assert secret_values(AgentSettings()) == passwords


def test_a_secret_is_removed_in_every_form() -> None:
    redact = make_redactor({'p%40"ü\\', "key", "key-long"})
    assert redact("key-long, key") == "[secret], [secret]"
    password = 'p@"ü\\'
    for text in (password, json.dumps(password), json.dumps(password, ensure_ascii=False)):
        assert redact(text).strip('"') == "[secret]"
    assert redact("p%40%22%C3%BC%5C") == "[secret]"


def test_without_secrets_the_text_stays() -> None:
    assert make_redactor(set())("a text") == "a text"
