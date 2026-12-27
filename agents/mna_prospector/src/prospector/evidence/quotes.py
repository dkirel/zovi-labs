"""Check that a quote really appears in the stored page."""

from __future__ import annotations

from agents_common.utils.text import normalize_text

MIN_QUOTE_CHARS = 12
MAX_QUOTE_CHARS = 1200
CONTEXT_CHARS = 700


def quote_problem(quote: str, text: str) -> str | None:
    """Return why a quote cannot be used, or None when the page contains it."""
    needle = normalize_text(quote)
    if len(needle) < MIN_QUOTE_CHARS:
        return f"quote is too short; copy at least {MIN_QUOTE_CHARS} characters"
    if len(needle) > MAX_QUOTE_CHARS:
        return f"quote is too long; copy at most {MAX_QUOTE_CHARS} characters"
    if needle not in normalize_text(text):
        return "quote was not found word for word in the stored page"
    return None


def quote_context(quote: str, text: str) -> str:
    """The quote with the text around it."""
    haystack, needle = normalize_text(text), normalize_text(quote)
    start = haystack.find(needle)
    if start < 0:
        return ""
    return haystack[max(0, start - CONTEXT_CHARS) : start + len(needle) + CONTEXT_CHARS]
