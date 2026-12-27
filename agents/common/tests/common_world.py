"""The smallest agent that can call models: one table, one prompt and one model profile."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from sqlalchemy.orm import DeclarativeBase

from agents_common.db import COLUMN_TYPES, ModelCallRecord, Record, schema_metadata
from agents_common.llm.config import ModelConfig, ModelPrice
from agents_common.prompting import PromptLibrary

SCHEMA = "some_agent"
PROMPTS = PromptLibrary(Path(__file__).parent / "prompts")


class Base(Record, DeclarativeBase):
    metadata = schema_metadata(SCHEMA)
    type_annotation_map = COLUMN_TYPES


class ModelCall(ModelCallRecord, Base):
    __tablename__ = "model_calls"


def make_models() -> ModelConfig:
    price = ModelPrice(
        as_of=date(2026, 11, 1),
        input_usd_per_million=1,
        output_usd_per_million=5,
        cache_read_usd_per_million=0.1,
        cache_write_usd_per_million=1.25,
    )
    return ModelConfig(
        version=1,
        provider="anthropic",
        pricing_review_days=30,
        roles={"grade": "some-model", "search": "some-model"},
        prices={"some-model": price},
    )
