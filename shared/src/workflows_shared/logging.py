"""Logging helper with a consistent format across projects."""

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

_default_level: int | str = logging.INFO
_loggers_at_default: set[logging.Logger] = set()


def get_logger(name: str, level: int | str | None = None) -> logging.Logger:
    """Return a logger that writes to stderr in the shared format.

    Without a level it uses the default, which `set_log_level` can change later.

    Calling it again with the same name returns the same logger without
    adding duplicate handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
    if level is None:
        _loggers_at_default.add(logger)
    else:
        _loggers_at_default.discard(logger)
    logger.setLevel(_default_level if level is None else level)
    return logger


def set_log_level(level: str) -> None:
    """Change the default level (INFO), also for loggers that already exist."""
    global _default_level
    _default_level = level.upper()
    for logger in _loggers_at_default:
        logger.setLevel(_default_level)
