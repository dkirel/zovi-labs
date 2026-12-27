"""An agent's table of model calls: every call is written down before it is sent.

A stored reply is reused when the same request comes round again. A call that was cut off waits
until an operator allows it to be sent again, because it may have been billed.

The cost of a call starts as the most it can be, and is corrected once it is known. What a call that
was cut off may have cost then still counts against the limits of a resumed run.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict
from typing import Any
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from agents_common.db import ModelCallRecord, SessionFactory
from agents_common.llm.errors import WaitingCallError
from agents_common.llm.provider import ProviderReply, ProviderRequest, Usage
from agents_common.locks import Lock, hold_lock
from agents_common.utils.text import sha256_hex

SHORT_KEY = 12
MIN_KEY_PREFIX = 8


class CallLog:
    """Writes to `table`, which mixes in `ModelCallRecord`.

    `retry_command` is what an operator runs to see waiting calls and allow a retry.
    """

    def __init__(
        self, sessions: SessionFactory, table: type[ModelCallRecord], retry_command: str
    ) -> None:
        self._sessions = sessions
        self._table = table
        self._retry_command = retry_command

    def exclusive(self, key: str) -> AbstractContextManager[Lock]:
        """Wait until nobody else, in this process or another, is sending this call.

        Hold it around `reply` and everything after. A pending call was then really cut off.
        """
        return hold_lock(self._sessions, f"{self._table.__name__}:{key}")

    def reply(self, key: str) -> ProviderReply | None:
        with self._sessions() as session:
            row = session.scalars(self._by_key(key)).first()
        if row is None or row.status == "failed":
            return None
        if row.response_json is not None:
            return ProviderReply(
                content=row.response_json["content"],
                stop_reason=row.response_json["stop_reason"],
                usage=Usage(
                    row.input_tokens,
                    row.output_tokens,
                    row.cache_read_tokens,
                    row.cache_write_tokens,
                    row.web_search_requests,
                ),
            )
        self.mark(key, "indeterminate")
        raise WaitingCallError(
            f"call {key[:SHORT_KEY]} was interrupted and may have been billed; "
            f"see `{self._retry_command}` to allow a retry"
        )

    def begin(
        self,
        key: str,
        request: ProviderRequest,
        run_id: UUID | None,
        stage: str | None,
        reserved: float,
    ) -> None:
        """Write the call down before it is sent, at the most that it can cost."""
        with self._sessions.begin() as session:
            row = session.scalars(self._by_key(key)).first()
            if row is None:
                row = self._table()
                row.request_key = key
                row.cost_usd = 0.0
                session.add(row)
            row.run_id = run_id
            row.stage = stage
            row.role = request.role
            row.model = request.model
            row.prompt_version = request.prompt_version
            row.status = "pending"
            # If this attempt is cut off, an older answer must not be taken for its reply.
            row.response_json = None
            row.cost_usd += reserved

    def complete(
        self, key: str, reply: ProviderReply, cost: float, latency_ms: int, reserved: float
    ) -> None:
        """Store the reply. Cost and tokens add up, since a repeated request is paid for again."""
        with self._sessions.begin() as session:
            row = session.scalars(self._by_key(key)).one()
            row.status = "completed"
            row.error = None
            row.response_json = {"content": reply.content, "stop_reason": reply.stop_reason}
            row.latency_ms = latency_ms
            row.cost_usd += cost - reserved
            for name, count in asdict(reply.usage).items():
                setattr(row, name, getattr(row, name) + count)

    def reject(self, key: str, error: str, reserved: float) -> None:
        """The provider did not run the call, so it cost nothing."""
        with self._sessions.begin() as session:
            row = session.scalars(self._by_key(key)).one()
            row.status = "failed"
            row.error = error
            row.cost_usd -= reserved

    def mark(self, key: str, status: str, error: str | None = None) -> None:
        with self._sessions.begin() as session:
            row = session.scalars(self._by_key(key)).one()
            row.status = status
            if error is not None:
                row.error = error

    def spent(self, run_id: UUID, stage: str | None = None) -> float:
        """Cost already recorded for a run, so that a resumed run keeps its original limits."""
        table = self._table
        query = select(func.coalesce(func.sum(table.cost_usd), 0.0)).where(table.run_id == run_id)
        if stage is not None:
            query = query.where(table.stage == stage)
        with self._sessions() as session:
            return float(session.scalars(query).one())

    def waiting(self) -> Sequence[ModelCallRecord]:
        """Calls that were cut off and may have been billed."""
        with self._sessions() as session:
            return self._waiting(session)

    def allow_retry(self, key_prefix: str) -> None:
        """Let one waiting call be sent, and maybe billed, again."""
        with self._sessions.begin() as session:
            matches = [
                row for row in self._waiting(session) if row.request_key.startswith(key_prefix)
            ]
            if len(key_prefix) < MIN_KEY_PREFIX or len(matches) != 1:
                raise ValueError(f"no single waiting call matches {key_prefix!r}")
            matches[0].status = "failed"
            matches[0].error = "retry allowed by the operator"

    def _waiting(self, session: Session) -> Sequence[ModelCallRecord]:
        return session.scalars(
            select(self._table)
            .where(self._table.status.in_(["indeterminate", "pending"]))
            .order_by(self._table.created_at)
        ).all()

    def _by_key(self, key: str) -> Select[ModelCallRecord]:
        return select(self._table).where(self._table.request_key == key)


def request_key(request: ProviderRequest, scope: str) -> str:
    """Identify a logical request, so that the same question is only ever paid for once.

    Unused fields are left out. Adding an optional one then keeps the keys of stored calls.
    """
    used = _without_unused(asdict(request))
    if request.search:
        used["search"] = _without_unused(used["search"])
    body = json.dumps({**used, "scope": scope}, sort_keys=True, default=str)
    return sha256_hex(body)


def _without_unused(fields: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value not in (None, [])}
