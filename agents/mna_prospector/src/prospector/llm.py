"""Model-call boundary and deterministic fake client for offline tests.

The live Anthropic adapter is intentionally not part of M0. Future provider
calls belong exclusively behind this module.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class ModelRequest(BaseModel):
    """Serializable description of one logical structured model request."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    input_data: dict[str, object]
    request_key: str = Field(min_length=1)


class ModelClient(Protocol):
    """Provider-independent contract for a structured model call."""

    def complete(self, request: ModelRequest, response_type: type[ResponseT]) -> ResponseT:
        """Return a validated structured response for a logical request."""
        ...


class FakeModelClient:
    """Offline client that returns preconfigured Pydantic responses."""

    def __init__(self, responses: dict[str, BaseModel] | None = None) -> None:
        self._responses = responses or {}
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest, response_type: type[ResponseT]) -> ResponseT:
        self.requests.append(request)
        try:
            response = self._responses[request.request_key]
        except KeyError as error:
            raise LookupError(f"no fake response for request {request.request_key!r}") from error
        return response_type.model_validate(response.model_dump())
