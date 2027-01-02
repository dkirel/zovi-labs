"""Fixtures for one made-up agent."""

import sys
from pathlib import Path

import pytest

# Test files are imported one by one, so shared helpers need their folder on the path.
sys.path.insert(0, str(Path(__file__).parent))

from common_world import SCHEMA, Base, ModelCall, make_models  # noqa: E402

from agents_common.db import SessionFactory, make_engine, make_session_factory  # noqa: E402
from agents_common.llm.call_log import CallLog  # noqa: E402
from agents_common.llm.config import ModelConfig  # noqa: E402
from agents_common.testing import sent_traces  # noqa: E402, F401  (used by name)


@pytest.fixture
def models() -> ModelConfig:
    return make_models()


@pytest.fixture
def sessions(tmp_path: Path) -> SessionFactory:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}", SCHEMA)
    Base.metadata.create_all(engine)
    return make_session_factory(engine)


@pytest.fixture
def log(sessions: SessionFactory) -> CallLog:
    return CallLog(sessions, ModelCall, retry_command="some-agent calls")
