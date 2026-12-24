"""Normalize names, phones and addresses for comparison."""

from __future__ import annotations

import re
import unicodedata

_COMPANY_SUFFIX = re.compile(r"\b(llc|inc|corp|co|ltd|pllc|lp|llp)\b\.?")


def normalize_name(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"['\u2019]", "", text).replace("&", " and ")
    text = _COMPANY_SUFFIX.sub(" ", text)
    return " ".join(re.findall(r"\w+", text))


def normalize_phone(phone: str) -> str | None:
    """Last ten digits, which identify a North American number however it is written."""
    digits = re.sub(r"\D", "", phone)
    return digits[-10:] if len(digits) >= 10 else None


def normalize_address(address: str | None) -> str:
    return " ".join(re.findall(r"\w+", (address or "").casefold()))
