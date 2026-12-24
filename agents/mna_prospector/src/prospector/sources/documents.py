"""Stored copies of fetched pages. A claim may only quote one of these."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from sqlalchemy import select

from prospector.db.models import Document
from prospector.db.session import SessionFactory
from prospector.sources.fetch import Fetcher
from prospector.sources.page import Page
from prospector.utils.text import sha256_hex
from prospector.utils.urls import normalize_url


class DocumentStore:
    """Fetches through a cache keyed by URL."""

    def __init__(
        self,
        fetcher: Fetcher,
        session_factory: SessionFactory,
        cache_days: int,
        now: Callable[[], datetime],
    ) -> None:
        self._fetcher = fetcher
        self._sessions = session_factory
        self._cache = timedelta(days=cache_days)
        self._now = now

    def cached(self, url: str) -> Document | None:
        query = (
            select(Document)
            .where(
                Document.url == normalize_url(url), Document.fetched_at >= self._now() - self._cache
            )
            .order_by(Document.fetched_at.desc())
        )
        with self._sessions() as session:
            return session.scalars(query).first()

    def get(self, url: str) -> Document:
        """Return a recent stored copy, or fetch and store the page."""
        existing = self.cached(url)
        if existing is not None:
            return existing
        return self.save(self._fetcher.fetch(url), "web")

    def save(self, page: Page, source_type: str) -> Document:
        """Store a page, reusing the previous copy when its content has not changed."""
        digest = sha256_hex(page.text)
        query = select(Document).where(
            Document.url == page.url,
            Document.content_hash == digest,
            Document.source_type == source_type,
        )
        with self._sessions.begin() as session:
            document = session.scalars(query).first()
            if document is None:
                document = Document(
                    url=page.url,
                    final_url=page.final_url,
                    published_on=page.published_on,
                    title=page.title,
                    content_hash=digest,
                    text=page.text,
                    links=list(page.links),
                    asset_hosts=page.asset_hosts,
                    source_type=source_type,
                )
                session.add(document)
            document.is_post = page.is_post
            document.fetched_at = self._now()
            session.flush()
            return document
