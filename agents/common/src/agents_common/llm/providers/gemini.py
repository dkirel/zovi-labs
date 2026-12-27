"""What Google's Gemini API does differently from other LangChain chat models."""

from __future__ import annotations

import re

from langchain_core.exceptions import ModelError, ModelRateLimitError

from agents_common.llm.providers.langchain import Integration


def _setup_problem(error: ModelError) -> str | None:
    text = str(error)
    # The error names the quota, such as `GenerateRequestsPerDayPerProjectPerModel-FreeTier`.
    if isinstance(error, ModelRateLimitError) and "PerDay" in text:
        return "Gemini's daily request quota is used up; run the command again tomorrow"
    # A bad key is reported as an invalid request.
    if "API key" in text:
        return f"Gemini refused the API key: {text}"
    return None


def _retry_after(error: ModelError) -> float:
    asked = re.search(r"retryDelay\W+([\d.]+)s", str(error))
    return float(asked.group(1)) if asked else 0


GEMINI = Integration(
    model_provider="google_genai",
    # Google's SDK counts the first attempt, and takes 0 for its default of five retries.
    max_retries=1,
    effort_aliases={"xhigh": "high", "max": "high"},
    setup_problem=_setup_problem,
    retry_after=_retry_after,
)
