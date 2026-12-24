"""Text helpers."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_PUNCTUATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00ad": None,
        "\u200b": None,
        "\ufeff": None,
    }
)


def normalize_text(text: str) -> str:
    """Remove whitespace and Unicode differences that a reader would not see."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).translate(_PUNCTUATION)).strip()


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(identifier: str) -> str:
    """`some_gate_id` -> `some gate id`."""
    return identifier.replace("_", " ")


def label(identifier: str) -> str:
    """`some_gate_id` -> `Some gate id`."""
    return words(identifier).capitalize()
