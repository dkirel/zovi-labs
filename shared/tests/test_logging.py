import logging

import pytest

from workflows_shared.logging import get_logger, set_log_level


def test_get_logger_formats_messages(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("tests.format")

    logger.info("hello")

    err = capsys.readouterr().err
    assert "| INFO     | tests.format | hello" in err


def test_get_logger_does_not_duplicate_handlers() -> None:
    first = get_logger("tests.dedupe")
    second = get_logger("tests.dedupe", level="DEBUG")

    assert first is second
    assert len(second.handlers) == 1
    assert second.level == logging.DEBUG


def test_the_default_level_applies_to_loggers_made_before_and_after() -> None:
    before = get_logger("tests.before")
    fixed = get_logger("tests.fixed", level="ERROR")
    try:
        set_log_level("debug")
        after = get_logger("tests.after")
        assert [logger.level for logger in (before, after, fixed)] == [
            logging.DEBUG,
            logging.DEBUG,
            logging.ERROR,
        ]
    finally:
        set_log_level("INFO")
