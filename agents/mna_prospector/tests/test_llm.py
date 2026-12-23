"""Offline tests for the structured model-client boundary."""

import pytest
from pydantic import BaseModel

from prospector.llm import FakeModelClient, ModelRequest


class SampleResponse(BaseModel):
    answer: str


def test_fake_client_validates_and_records_structured_response() -> None:
    client = FakeModelClient({"key": SampleResponse(answer="supported")})
    request = ModelRequest(
        role="grade",
        model="fake-model",
        prompt_version="grade-v1",
        input_data={"evidence": "synthetic"},
        request_key="key",
    )

    result = client.complete(request, SampleResponse)

    assert result.answer == "supported"
    assert client.requests == [request]


def test_fake_client_fails_for_unconfigured_request() -> None:
    client = FakeModelClient()
    request = ModelRequest(
        role="verify",
        model="fake-model",
        prompt_version="verify-v1",
        input_data={},
        request_key="missing",
    )
    with pytest.raises(LookupError, match="no fake response"):
        client.complete(request, SampleResponse)
