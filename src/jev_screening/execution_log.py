"""Append execution-session telemetry without changing inference evidence or schema."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import TextIO
from uuid import uuid4

from .client import RequestTiming
from .execution import Outcome
from .experiment_db import utc_now


def log_path(database: Path) -> Path:
    database = database.resolve()
    return database.with_name(database.name + ".jev-execution.jsonl")


def peak_in_flight(intervals: list[RequestTiming]) -> int:
    boundaries = sorted((instant, change) for span in intervals if span.started < span.ended
                        for instant, change in ((span.started, 1), (span.ended, -1)))
    current = peak = 0
    for _, change in boundaries:
        current += change
        peak = max(peak, current)
    return peak


class ExecutionLog:
    def __init__(self, file: TextIO, *, experiment_id: str, input_sha256: str, backend: str, concurrency: int,
                 started: float, started_utc: str, server: dict | None = None):
        self.file = file
        self.started = started
        self.context = {"session_id": uuid4().hex, "experiment_id": experiment_id, "experiment_input_sha256": input_sha256,
                        "backend": backend, "configured_concurrency": concurrency}
        self.intervals: list[RequestTiming] = []
        self.counts: Counter = Counter()
        self.usage: dict[str, Decimal] = {}
        self.usage_observations: Counter = Counter()
        self.operations: Counter = Counter()
        # A self-hosted Kev session records the served run, device, dtype, and calibration.
        self.write("session_started", started_utc=started_utc, **({"server": server} if server else {}))

    def write(self, event: str, **fields) -> None:
        started = perf_counter()
        self.file.write(json.dumps({"event": event, **self.context, **fields}, default=str, allow_nan=False) + "\n")
        self.file.flush()
        self.operations["logging"] += perf_counter() - started

    def offsets(self, **instants: float | None) -> dict[str, float | None]:
        return {key: instant - self.started if instant is not None else None for key, instant in instants.items()}

    def dispatch_attempt(self, *, article_id: str, ordinal: int, attempt: int, request_sha256: str, dispatch_utc: str) -> None:
        self.counts["dispatched_attempts"] += 1
        self.counts["retries"] += attempt > 1
        self.write("attempt_dispatched", article_id=article_id, sample_ordinal=ordinal, attempt=attempt,
                   request_sha256=request_sha256, dispatch_utc=dispatch_utc)

    def complete_attempt(self, outcome: Outcome, *, article_id: str, ordinal: int, attempt: int, request_sha256: str,
                         ready: float, queued: float, first_dispatch: float, dispatch_utc: str,
                         persisted: float, persisted_utc: str, retry_delay: float | None, checkpoints: dict) -> None:
        exchange = outcome.exchange
        timing = exchange.timing
        if timing is not None:
            self.intervals.append(timing)
        self.counts["completed_attempts"] += 1
        self.counts["accepted_predictions"] += outcome.error is None
        self.counts["failed_attempts"] += outcome.error is not None
        self.counts["rate_limit_responses"] += exchange.http_status == 429
        self.counts["transport_timeouts"] += exchange.timed_out
        self.counts["http_timeout_responses"] += exchange.http_status in (408, 504, 524)
        for key in ("input_tokens", "output_tokens", "cost_usd"):
            if (value := exchange.metadata.get(key)) is not None:
                self.usage[key] = self.usage.get(key, Decimal(0)) + Decimal(value)
                self.usage_observations[key] += 1
        terminal = retry_delay is None
        offsets = self.offsets(eligible=ready, http_start=timing.started if timing else None,
                               http_send_headers=timing.sending if timing else None,
                               http_end=timing.ended if timing else None,
                               persistence_commit=persisted, **checkpoints)
        self.write("attempt_completed", article_id=article_id, sample_ordinal=ordinal, attempt=attempt, request_sha256=request_sha256,
                   dispatch_utc=dispatch_utc, request_started_utc=timing.started_utc if timing else None,
                   request_completed_utc=timing.ended_utc if timing else None, persisted_utc=persisted_utc,
                   http_latency_ms=exchange.latency_ms, queueing_seconds=max(0.0, timing.started - ready) if timing else None,
                   article_processing_seconds=persisted - first_dispatch if terminal else None,
                   article_end_to_end_seconds=persisted - queued if terminal else None,
                   http_status=exchange.http_status, timed_out=exchange.timed_out, status="error" if outcome.error else "ok",
                   error_message=outcome.error, retryable=exchange.retryable, retry_after_seconds=exchange.retry_after_seconds,
                   scheduled_retry_delay_seconds=retry_delay, cache_headers=exchange.cache_headers,
                   offsets_seconds=offsets, **exchange.metadata)

    def finish(self, *, initialized: float, finalized: float, eligible: int, accepted: int, failed: int, pending: int,
               recovered: int, interrupted: bool, admission_stopped: bool, initialization: dict) -> None:
        ended = perf_counter()
        elapsed = ended - self.started
        # A missing HTTP interval can hide overlap, so omit session-wide HTTP rates in that case.
        dispatched = self.counts["dispatched_attempts"]
        measured = len(self.intervals) == dispatched
        fields = ("completed_attempts", "accepted_predictions", "failed_attempts", "retries", "rate_limit_responses",
                  "transport_timeouts", "http_timeout_responses")
        self.write("session_finished", ended_utc=utc_now(), wall_seconds=elapsed, initialization_seconds=initialized - self.started,
                   finalization_seconds=ended - finalized, eligible_articles=eligible, accepted_articles=accepted,
                   failed_articles=failed, pending_articles=pending, dispatched_attempts=dispatched,
                   recovered_attempts=recovered, interrupted=interrupted, admission_stopped=admission_stopped,
                   **{field: self.counts[field] for field in fields}, timed_requests=len(self.intervals),
                   actual_maximum_in_flight=peak_in_flight(self.intervals) if measured else None,
                   mean_in_flight=sum(span.ended - span.started for span in self.intervals) / elapsed if measured else None,
                   accepted_predictions_per_second=self.counts["accepted_predictions"] / elapsed,
                   requests_per_second=dispatched / elapsed if measured else None,
                   operation_seconds={key: value for key, value in self.operations.items() if not key.endswith("_transactions")},
                   transaction_counts={key.removesuffix("_transactions"): value for key, value in self.operations.items()
                                       if key.endswith("_transactions")},
                   initialization_breakdown_seconds=initialization,
                   **{field: self.usage.get(field) for field in ("input_tokens", "output_tokens", "cost_usd")},
                   usage_observations=dict(self.usage_observations))
