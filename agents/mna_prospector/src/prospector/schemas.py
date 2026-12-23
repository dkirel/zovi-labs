"""Base for records whose shape must match exactly."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Rejects unknown fields, in config files and model answers alike."""

    model_config = ConfigDict(extra="forbid")
