import logging

import pytest

from workflows_shared.logging import get_logger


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
