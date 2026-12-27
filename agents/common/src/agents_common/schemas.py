"""Base for records whose shape must match exactly."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

NonEmptyStr = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    """Rejects unknown fields, in config files and model answers alike."""

    model_config = ConfigDict(extra="forbid")
