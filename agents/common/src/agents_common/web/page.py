"""Read a fetched page: its text, date, links and third-party hosts. Never uses the network."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urljoin, urlsplit

import trafilatura
from lxml import html as lxml_html

from agents_common.utils.urls import host_of, normalize_url

MAX_LINKS = 150
_POST_SECTIONS = frozenset(
    {"blog", "blogs", "news", "press", "posts", "post", "articles", "stories", "journal", "updates"}
)
_LIVE_PAGE_WORDS = frozenset(
    {"about", "contact", "pricing", "prices", "rates", "location", "locations", "hours", "team"}
    | {"faq", "services", "book", "careers", "membership", "memberships", "franchise"}
    | {"schedule", "shop", "home", "index"}
)
_ARTICLE_MARKUP = re.compile(
    r"article:published_time|[\"']@type[\"']\s*:\s*\[?\s*[\"'](BlogPosting|NewsArticle|Article)[\"']",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Page:
    url: str
    final_url: str
    title: str | None
    text: str
    published_on: date | None
    links: list[dict[str, str]] = field(default_factory=list)
    asset_hosts: list[str] = field(default_factory=list)
    is_post: bool = False


def parse_page(markup: str, url: str, final_url: str) -> Page:
    """Extract text, date, links and third-party hosts from HTML."""
    # NUL cannot be stored in Postgres text, and an XML declaration makes lxml refuse a str.
    markup = re.sub(r"^\s*<\?xml[^>]*\?>", "", markup.replace("\x00", ""))
    try:
        tree = lxml_html.document_fromstring(markup)
    except (ValueError, lxml_html.etree.ParserError):
        return Page(url, final_url, None, "", None)
    links: dict[str, dict[str, str]] = {}
    for anchor in tree.iter("a"):
        target = _absolute(final_url, anchor.get("href"))
        if target and target not in links and len(links) < MAX_LINKS:
            links[target] = {"url": target, "text": " ".join(anchor.text_content().split())[:80]}
    own_host = host_of(final_url)
    assets = {
        host_of(target)
        for tag, attribute in (("script", "src"), ("iframe", "src"), ("link", "href"))
        for element in tree.iter(tag)
        if (target := _absolute(final_url, element.get(attribute)))
    } - {own_host, ""}
    metadata = trafilatura.extract_metadata(markup, default_url=final_url, extensive=False)
    title = tree.findtext(".//title")
    return Page(
        url=url,
        final_url=final_url,
        title=" ".join(title.split())[:300] if title else None,
        text=_readable_text(tree, markup),
        published_on=_parse_date(metadata.date if metadata else None),
        links=list(links.values()),
        asset_hosts=sorted(assets),
        is_post=is_post(markup, final_url),
    )


def is_post(markup: str, url: str) -> bool:
    """True for a dated post or article, which speaks for its own day and not for today.

    A publication date alone does not tell: site builders also put one on ordinary pages. So the
    address decides where it can, and article markup only for the rest.
    """
    parts = [part for part in urlsplit(url).path.lower().split("/") if part]
    if not parts or parts[-1] in _POST_SECTIONS:
        return False
    if any(part in _POST_SECTIONS or re.fullmatch(r"(19|20)\d\d", part) for part in parts[:-1]):
        return True
    words = re.split(r"[-_.]", parts[-1])
    if len(words) <= 3 and _LIVE_PAGE_WORDS.intersection(words):
        return False
    return bool(_ARTICLE_MARKUP.search(markup))


def _readable_text(tree: Any, markup: str) -> str:
    """Prefer article extraction, but keep the whole page when that drops most of it.

    Business home pages are rarely articles, and hours, prices and addresses sit in blocks
    that an article extractor treats as clutter.
    """
    article = trafilatura.extract(markup, favor_recall=True, include_comments=False) or ""
    for element in tree.xpath("//script|//style|//noscript|//template|//svg"):
        element.drop_tree()
    body = tree.find(".//body")
    lines = (" ".join(line.split()) for line in (body if body is not None else tree).itertext())
    full = "\n".join(line for line in lines if line)
    return article if len(article) >= 0.6 * len(full) else full


def _absolute(base: str, href: str | None) -> str | None:
    if not href:
        return None
    try:
        target = normalize_url(urljoin(base, href.strip()))
        return target if urlsplit(target).scheme in ("http", "https") else None
    except ValueError:
        return None


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value[:10]) if value else None
    except ValueError:
        return None
