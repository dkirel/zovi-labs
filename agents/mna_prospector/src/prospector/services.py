"""Dependencies shared by the graph and the batch steps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from prospector.config import ResolvedConfig
from prospector.db.session import SessionFactory
from prospector.llm.gateway import ModelGateway
from prospector.reference import ReferenceData
from prospector.sources.documents import DocumentStore


def now_utc() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Services:
    config: ResolvedConfig
    sessions: SessionFactory
    gateway: ModelGateway
    documents: DocumentStore
    reference: ReferenceData
    now: Callable[[], datetime] = now_utc

    @property
    def today(self) -> date:
        return self.now().date()
