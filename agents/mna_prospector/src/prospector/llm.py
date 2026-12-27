"""Prospector's side of the shared model gateway: its prompts and its call log."""

from __future__ import annotations

from pathlib import Path

from agents_common.db import SessionFactory
from agents_common.llm.call_log import CallLog
from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import CostMeter
from agents_common.llm.gateway import ModelGateway
from agents_common.llm.provider import Provider
from agents_common.prompting import PromptLibrary
from prospector.db.models import ModelCall

PROMPTS = PromptLibrary(Path(__file__).parent / "prompts")


def open_call_log(sessions: SessionFactory) -> CallLog:
    return CallLog(sessions, ModelCall, retry_command="prospector calls")


def make_gateway(
    provider: Provider,
    sessions: SessionFactory,
    models: ModelConfig,
    meter: CostMeter,
    search_provider: Provider | None = None,
) -> ModelGateway:
    return ModelGateway(provider, open_call_log(sessions), PROMPTS, models, meter, search_provider)
