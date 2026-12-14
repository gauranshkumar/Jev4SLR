"""Plan, execute, and export an experiment on a registered sample."""

import hashlib
import json
import math
import re
import signal
import sqlite3
from collections import Counter, deque
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from heapq import heappop, heappush
from pathlib import Path
from threading import Event, current_thread, main_thread
from time import perf_counter

from . import client, experiment_db as store, screening, screening_protocols
from .execution import BACKENDS, Outcome, ScreeningSession
from .execution_log import ExecutionLog, log_path
from .research import reference_label
from .storage import csv_bytes, new_artifacts

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_CONCURRENCY = 1
BIBTEX_ENTRY = re.compile(r"^@[A-Za-z]+\s*[{(]")
EXPORT_FIELDS = (
    "experiment_id", "dataset", "sample_id", "article_id", "prompt", "model", "primitive",
    "probability_include", "probability_exclude", "native_choice", "native_confidence", "threshold",
    "predicted_decision", "reference_decision", "latency_ms", "input_tokens", "output_tokens", "cost_usd",
    "status", "error_message", "model_returned", "native_noul", "timestamp_utc", "selected_attempt",
    "attempt_count", "backend",
    "probability_maybe_include", "probability_maybe_exclude", "choice_options",
)
ATTEMPT_FIELDS = (
    "status", "retryable", "error_message", "http_status", "model_returned", "response_id", "provider",
    "native_noul", "native_choice", "native_confidence", "probability_include", "probability_exclude",
    "predicted_decision", "probability_maybe_include", "probability_maybe_exclude", "latency_ms",
    "input_tokens", "output_tokens", "cost_usd", "response_json",
)


@dataclass(frozen=True)
class Config:
    name: str
    dataset: str
    sample: str
    prompt: str
    model: str = client.DEFAULT_MODEL
    primitive: str = "noul"
    threshold: Decimal = screening.DEFAULT_THRESHOLD
    timeout: float = client.DEFAULT_TIMEOUT
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    backend: str = "openrouter"
    choice_options: int = 2


@dataclass(frozen=True)
class Plan:
    config: Config
    requests: dict[str, bytes]
    fingerprint: str


def load_config(db: sqlite3.Connection, name: str) -> Config:
    row = db.execute("""SELECT e.*, d.Name AS dataset, p.prompt_id FROM jev_experiments e
        JOIN jev_samples s ON s.sample_id = e.sample_id JOIN Dataset d ON d.DatasetID = s.dataset_id
        JOIN jev_prompts p ON p.prompt_key = e.prompt_key WHERE e.experiment_id = ?""", (name,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown experiment {name!r}.")
    return Config(name, row["dataset"], row["sample_id"], row["prompt_id"], row["model"], row["primitive"],
                  Decimal(row["threshold"]), row["timeout_seconds"], row["max_attempts"], row["backend"],
                  row["choice_options"])


def require_same_backend(backends: Iterable[str]) -> None:
    if len(set(backends)) > 1:
        raise ValueError("Experiments from different backends (MockJev, OpenRouter, Kev) require separate exports "
                         "and evaluation reports.")


def model_pattern(backend: str) -> re.Pattern:
    return client.KEV_MODEL if backend == "kev" else client.VERSIONED_MODEL


def article_bibtex(value: str | None) -> str | None:
    """Unwrap the source export's quoting and skip missing-value placeholders."""
    text = (value or "").strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()
    if text.casefold() in ("", "nan", "null", "none"):
        return None
    if not BIBTEX_ENTRY.match(text):
        raise ValueError("Expected a BibTeX entry or a missing-value placeholder.")
    return text


def prepare(db: sqlite3.Connection, config: Config, *, include_bibtex: bool = False,
            timing: dict | None = None, register: bool = True) -> Plan:
    if not all(value.strip() for value in (config.name, config.dataset, config.sample, config.prompt)):
        raise ValueError("Experiment, dataset, sample, and prompt identifiers must contain text.")
    if config.backend not in BACKENDS or config.choice_options not in (2, 4):
        raise ValueError("Invalid backend or number of Choice options.")
    if not model_pattern(config.backend).fullmatch(config.model) or config.primitive not in screening.PRIMITIVES:
        raise ValueError("Use a versioned Jev model (or a pinned Kev run for Kev) and the noul or choice primitive.")
    if config.primitive == "noul" and config.choice_options != 2:
        raise ValueError("Four options are only supported for Choice.")
    if not config.threshold.is_finite() or not 0 <= config.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if not math.isfinite(config.timeout) or config.timeout <= 0 or config.max_attempts < 1:
        raise ValueError("Timeout and maximum attempts must be positive.")

    with store.transaction(db) if register else nullcontext():
        sample = store.sample_record(db, config.sample)
        if config.dataset.casefold() != sample["dataset"].casefold():
            raise ValueError(f"Sample {config.sample!r} belongs to {sample['dataset']!r}, not {config.dataset!r}.")
        config = replace(config, dataset=sample["dataset"], timeout=float(config.timeout))
        prompt = store.read_prompt(db, sample["dataset_id"], config.prompt)
        protocol = screening_protocols.for_request(db, prompt, config.primitive, config.choice_options)
        criteria = protocol.criteria
        bibtex_field = ", a.Bibtex" if include_bibtex else ""
        members = db.execute(f"""SELECT m.article_id, m.ordinal, a.DatasetID, a.Title, a.Abstract{bibtex_field}
            FROM jev_sample_articles m LEFT JOIN Articles a ON a.Key = m.article_id
            WHERE m.sample_id = ? ORDER BY m.ordinal""", (config.sample,)).fetchall()
        if not members or len(members) != json.loads(sample["metadata_json"])["actual_size"]:
            raise ValueError(f"Sample {config.sample!r} has an invalid membership count.")
        snapshot = store.experiment_snapshot(sample, config.name)
        frozen = {entry.article.article_id: entry.article for entry in snapshot.references} if snapshot else {}
        changed_inputs = f"Experiment {config.name!r} has changed configuration, sample, articles, or prompt."
        if snapshot is not None and list(frozen) != [row["article_id"] for row in members]:
            raise ValueError(changed_inputs)
        constructing = perf_counter()
        requests = {}
        for row in members:
            if row["DatasetID"] != sample["dataset_id"]:
                raise ValueError(f"Article {row['article_id']!r} no longer belongs to the sample dataset.")
            title, abstract = row["Title"], row["Abstract"]
            if not title or not title.strip() or not abstract or not abstract.strip():
                raise ValueError(f"Article {row['article_id']!r} must have a title and an abstract.")
            payload = screening.build_request(title=title, abstract=abstract, instructions=prompt["instructions"],
                                              primitive=config.primitive, model=config.model,
                                              choice_options=config.choice_options)
            payload["questions"][screening.QUESTION_ID]["criteria"] = criteria
            if include_bibtex:
                bibtex = article_bibtex(row["Bibtex"])
                if bibtex is not None:
                    payload["state"]["bibtex"] = bibtex
            if snapshot is not None:
                original = frozen[row["article_id"]]
                if ((title, abstract) != (original.title, original.abstract) or
                        (include_bibtex and payload["state"].get("bibtex") != article_bibtex(original.bibtex))):
                    raise ValueError(f"{changed_inputs} Article {row['article_id']!r} differs from its frozen content.")
            requests[row["article_id"]] = screening.encode_request(payload)
        fingerprinting = perf_counter()
        provenance = {
            "config": asdict(config), "prompt_sha256": prompt["adapted_sha256"],
            "requests": [(row["ordinal"], row["article_id"],
                          hashlib.sha256(requests[row["article_id"]]).hexdigest()) for row in members],
        }
        if include_bibtex:
            provenance["include_bibtex"] = True
        if prompt["adapted_file"].startswith(screening_protocols.ARCHIVED_PREFIX):
            provenance["protocol_sha256"] = protocol.sha256
        fingerprint = hashlib.sha256(json.dumps(provenance, default=str, sort_keys=True).encode()).hexdigest()
        if timing is not None:
            timing.update(request_construction=fingerprinting - constructing, fingerprinting=perf_counter() - fingerprinting)
        saved = db.execute("SELECT input_sha256, prompt_key FROM jev_experiments WHERE experiment_id = ?",
                           (config.name,)).fetchone()
        if saved is None:
            if not register:
                raise ValueError(f"Experiment {config.name!r} was not registered in the benchmark plan.")
            if snapshot is None:
                store.freeze_new_experiment_reference(db, sample, config.name, list(requests))
            db.execute("""INSERT INTO jev_experiments
                (experiment_id, sample_id, prompt_key, model, primitive, threshold, timeout_seconds,
                 max_attempts, input_sha256, created_utc, backend, choice_options)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                       (config.name, config.sample, prompt["prompt_key"], config.model, config.primitive,
                        str(config.threshold), config.timeout, config.max_attempts, fingerprint, store.utc_now(),
                        config.backend, config.choice_options))
        elif tuple(saved) != (fingerprint, prompt["prompt_key"]) or load_config(db, config.name) != config:
            raise ValueError(changed_inputs)
    return Plan(config, requests, fingerprint)


@contextmanager
def execution_lock(database: Path):
    # A separate SQLite file supplies a process-scoped lock without blocking status or export reads.
    lock_path = database.resolve().with_name(database.name + ".jev-lock")
    with closing(sqlite3.connect(lock_path, timeout=0, isolation_level=None)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Cannot acquire the experiment execution lock: {exc}") from exc
        yield


def selected_attempts(db: sqlite3.Connection, name: str) -> dict[str, sqlite3.Row]:
    """Use the accepted success, or the newest attempt if there is no success."""
    return {row["article_id"]: row for row in db.execute("""
        SELECT a.*, (
            SELECT COUNT(*) FROM jev_attempts b
            WHERE b.experiment_id = a.experiment_id AND b.article_id = a.article_id
        ) AS attempt_count FROM jev_attempts a
        WHERE a.experiment_id = ? AND a.attempt = (
            SELECT COALESCE(MAX(CASE WHEN b.status = 'ok' THEN b.attempt END), MAX(b.attempt))
            FROM jev_attempts b
            WHERE b.experiment_id = a.experiment_id AND b.article_id = a.article_id
        )""", (name,))}


def print_status(db: sqlite3.Connection, config: Config, *, elapsed: float | None = None) -> tuple[int, int, int]:
    sample_size = db.execute("SELECT count(*) FROM jev_sample_articles WHERE sample_id = ?",
                             (config.sample,)).fetchone()[0]
    counts = Counter(row["status"] for row in selected_attempts(db, config.name).values())
    ok, failed = counts["ok"], counts["error"]
    remaining = sample_size - ok - failed
    print(f"{config.name} | {config.dataset} / {config.prompt} | {config.primitive} | {config.model} | "
          f"{config.backend} | sample {config.sample} ({sample_size})", flush=True)
    timing = f" | elapsed {elapsed:.1f}s" if elapsed is not None else ""
    print(f"Successful {ok}, failed {failed}, remaining {remaining}{timing}", flush=True)
    return ok, failed, remaining


def print_usage(db: sqlite3.Connection, name: str) -> None:
    rows = db.execute("SELECT input_tokens, output_tokens, cost_usd FROM jev_attempts WHERE experiment_id = ?",
                      (name,)).fetchall()
    totals = []
    for index, label in enumerate(("input tokens", "output tokens", "USD")):
        values = [row[index] for row in rows if row[index] is not None]
        if values:
            totals.append(f"{sum(Decimal(value) for value in values)} {label}")
    if totals:
        print("Recorded API usage across attempts: " + ", ".join(totals))


def _start_attempt(db: sqlite3.Connection, name: str, article: str, attempt: int, request: bytes) -> None:
    db.execute("""INSERT INTO jev_attempts
        (experiment_id, article_id, attempt, timestamp_utc, status, request_json) VALUES (?, ?, ?, ?, 'running', ?)""",
        (name, article, attempt, store.utc_now(), request))


def _finish_attempt(db: sqlite3.Connection, name: str, article: str, attempt: int, outcome: Outcome) -> None:
    record = outcome.record()
    record.update(predicted_decision=record.get("decision"), response_json=outcome.exchange.response_json,
                  retryable=int(outcome.error is not None and outcome.exchange.retryable))
    values = [record.get(field) for field in ATTEMPT_FIELDS]
    arguments = tuple(str(value) if isinstance(value, Decimal) else value for value in values)
    assignments = ", ".join(f"{field} = ?" for field in ATTEMPT_FIELDS)
    updated = db.execute(f"UPDATE jev_attempts SET {assignments} "
                         "WHERE experiment_id = ? AND article_id = ? AND attempt = ? AND status = 'running'",
                         (*arguments, name, article, attempt))
    if updated.rowcount != 1:
        raise ValueError("The active attempt changed before the response could be recorded.")


def validate_concurrency(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("Concurrency must be a positive integer.")
    return value


def dry_run(db: sqlite3.Connection, plan: Plan, *, concurrency: int = DEFAULT_CONCURRENCY) -> None:
    validate_concurrency(concurrency)
    config = plan.config
    previous = selected_attempts(db, config.name)
    eligible = sum(_can_attempt(previous.get(article), config.max_attempts) for article in plan.requests)
    print_status(db, config)
    print(f"Dry run validated {len(plan.requests)} requests, {eligible} eligible for execution at concurrency {concurrency}.")
    print(f"Input SHA-256: {plan.fingerprint}")


def _can_attempt(previous: sqlite3.Row | None, limit: int) -> bool:
    return previous is None or (previous["attempt"] < limit and
                                (previous["status"] == "running" or
                                 (previous["status"] == "error" and bool(previous["retryable"]))))


@contextmanager
def _interrupt_on_sigint():
    interrupted = Event()
    if current_thread() is not main_thread():
        yield interrupted
        return
    # A cooperative stop keeps SIGINT from interrupting a SQLite write or losing a finished future.
    previous = signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    try:
        yield interrupted
    finally:
        signal.signal(signal.SIGINT, previous)


@dataclass(frozen=True)
class _Job:
    article_id: str
    ordinal: int
    attempt: int
    ready: float


@dataclass(frozen=True)
class _Dispatched:
    job: _Job
    utc: str
    sha256: str
    checkpoints: dict


def _retry_delay(attempt: int, outcome: Outcome) -> float:
    return max(2 ** min(attempt - 1, 3), outcome.exchange.retry_after_seconds or 0)


def _submit_timed(session: ScreeningSession, request: bytes, settings: dict) -> tuple[Outcome, float, float]:
    began = perf_counter()
    outcome = session.submit(request, **settings)
    return outcome, began, perf_counter()


def _register_ready(db, plan: Plan, slots: int, ready: deque[_Job], delayed: list, log: ExecutionLog,
                    interrupted: Event) -> list[tuple[_Job, float]]:
    if not slots or interrupted.is_set():
        return []
    selected = []
    while len(selected) < slots:
        if delayed and delayed[0][0] <= perf_counter():
            selected.append(heappop(delayed)[2])
        elif ready:
            selected.append(ready.popleft())
        else:
            break
    if not selected:
        return []
    starts = []
    began = perf_counter()
    with store.transaction(db, timing=log.operations, operation="registration"):
        for job in selected:
            starts.append(perf_counter())
            _start_attempt(db, plan.config.name, job.article_id, job.attempt, plan.requests[job.article_id])
    log.operations["registration"] += perf_counter() - began
    return list(zip(selected, starts))


def _completed_results(active, done, interrupted):
    results = []
    for future in done:
        retrieving = perf_counter()
        dispatched = active.pop(future)
        worker_start = worker_finish = None
        try:
            outcome, worker_start, worker_finish = future.result()
        except KeyboardInterrupt:
            interrupted.set()
            continue  # Leave the durable running attempt recoverable on resume.
        except Exception as exc:
            message = f"Inference worker failed ({type(exc).__name__})."
            outcome = Outcome(client.Exchange(error=message), None, message)
        timing = {**dispatched.checkpoints, "worker_start": worker_start, "worker_finish": worker_finish,
                  "retrieval": retrieving}
        results.append((dispatched, outcome, timing))
    return results


def _schedule(db, plan: Plan, session: ScreeningSession, connection, pool: ThreadPoolExecutor, size: int,
              ready: deque[_Job], log: ExecutionLog, initialized: float, interrupted: Event, on_attempt,
              accepted: int, failed: int) -> bool:
    config = plan.config
    active = {}
    delayed = []
    first_dispatch = {}
    admission_stopped = False
    settings = {"model": config.model, "primitive": config.primitive, "threshold": config.threshold,
                "timeout": config.timeout, "choice_options": config.choice_options, "connection": connection}

    while active or ready or delayed:
        admitted = [] if admission_stopped or any(task.done() for task in active) else _register_ready(
            db, plan, size - len(active), ready, delayed, log, interrupted)
        dispatch = perf_counter()
        observations = []
        for job, registering in admitted:
            request = plan.requests[job.article_id]
            dispatch_utc = store.utc_now()
            submitting = perf_counter()
            first_dispatch.setdefault(job.article_id, submitting)
            future = pool.submit(_submit_timed, session, request, settings)
            log.operations["submission"] += perf_counter() - submitting
            sha = hashlib.sha256(request).hexdigest()
            observation = _Dispatched(job, dispatch_utc, sha,
                                      dict(registration_start=registering, registration_commit=dispatch, submission=submitting))
            active[future] = observation
            observations.append(observation)
        for observation in observations:
            job = observation.job
            log.dispatch_attempt(article_id=job.article_id, ordinal=job.ordinal, attempt=job.attempt,
                                 request_sha256=observation.sha256, dispatch_utc=observation.utc)

        if not active:
            if interrupted.is_set() or admission_stopped or not delayed:
                break
            interrupted.wait(max(0.0, min(0.25, delayed[0][0] - perf_counter())))
            continue

        # Poll for a stop even when waiting for the next completion or a retry deadline.
        delay = max(0.0, min(0.25, delayed[0][0] - perf_counter())) if delayed and len(active) < size and not (
            admission_stopped or interrupted.is_set()) else 0.25
        waiting = perf_counter()
        done, unfinished = wait(active, timeout=delay, return_when=FIRST_COMPLETED)
        log.operations["waiting_for_future"] += perf_counter() - waiting
        collecting = perf_counter()
        completed = _completed_results(active, done | {future for future in unfinished if future.done()}, interrupted)
        log.operations["future_retrieval"] += perf_counter() - collecting
        if not completed:
            continue
        persisting = perf_counter()
        with store.transaction(db, timing=log.operations, operation="persistence"):
            for dispatched, outcome, checkpoints in completed:
                checkpoints["persistence_start"] = perf_counter()
                job = dispatched.job
                _finish_attempt(db, config.name, job.article_id, job.attempt, outcome)
        persisted = perf_counter()
        persisted_utc = store.utc_now()
        log.operations["persistence"] += persisted - persisting
        for dispatched, outcome, checkpoints in completed:
            job = dispatched.job
            if outcome.exchange.http_status in (401, 402, 403) and not admission_stopped:
                admission_stopped = True
                print(f"Stopped after {outcome.error} Already dispatched attempts will finish.", flush=True)
            retry = None
            if (outcome.error and outcome.exchange.retryable and job.attempt < config.max_attempts
                    and not (interrupted.is_set() or admission_stopped)):
                retry = _retry_delay(job.attempt, outcome)
                when = persisted + retry
                heappush(delayed, (when, job.ordinal, replace(job, attempt=job.attempt + 1, ready=when)))
            accepted += outcome.error is None
            failed += outcome.error is not None and retry is None
            log.complete_attempt(outcome, article_id=job.article_id, ordinal=job.ordinal, attempt=job.attempt,
                                 request_sha256=dispatched.sha256, ready=job.ready, queued=initialized,
                                 first_dispatch=first_dispatch[job.article_id], dispatch_utc=dispatched.utc,
                                 persisted=persisted, persisted_utc=persisted_utc, retry_delay=retry, checkpoints=checkpoints)
            if on_attempt is not None:
                callback_started = perf_counter()
                try:
                    on_attempt(job.article_id, job.attempt, outcome)
                except KeyboardInterrupt:
                    interrupted.set()
                log.operations["attempt_callbacks"] += perf_counter() - callback_started
            elapsed = perf_counter() - log.started
            total = len(plan.requests)
            pending = total - accepted - failed - len(active)
            speed = log.counts["accepted_predictions"] / elapsed
            reporting = perf_counter()
            remaining = total - accepted - failed
            eta = f"{remaining / speed:.1f}s" if speed else "unavailable"
            print(f"{config.dataset} / {config.name} | Articles {accepted + failed}/{total} complete | "
                  f"Successful {accepted} | Failed {failed} | Remaining {remaining} | "
                  f"Pending {pending} | Outstanding {len(active)} | Retries {log.counts['retries']} | "
                  f"Elapsed {elapsed:.1f}s | ETA {eta} | {speed:.2f} accepted/s", flush=True)
            log.operations["progress"] += perf_counter() - reporting
    return admission_stopped


def execute(db: sqlite3.Connection, database: Path, config: Config, *, include_bibtex: bool = False,
            concurrency: int = DEFAULT_CONCURRENCY, on_attempt: Callable[[str, int, Outcome], None] | None = None) -> int:
    validate_concurrency(concurrency)
    started, started_utc = perf_counter(), store.utc_now()
    with _interrupt_on_sigint() as interrupted, execution_lock(database):
        preparing = perf_counter()
        initialization = {"execution_lock": preparing - started}
        plan = prepare(db, config, include_bibtex=include_bibtex, timing=initialization)
        initialization["prepare"] = perf_counter() - preparing
        recovery_started = perf_counter()
        config = plan.config
        recovered = db.execute("""UPDATE jev_attempts SET status = 'error', retryable = 1,
                      error_message = 'Interrupted before a response was persisted.'
                      WHERE experiment_id = ? AND status = 'running'""", (config.name,)).rowcount
        previous = selected_attempts(db, config.name)
        accepted, _, _ = print_status(db, config)
        eligible = [(ordinal, article, previous.get(article)) for ordinal, article in enumerate(plan.requests, 1)
                    if _can_attempt(previous.get(article), config.max_attempts)]
        initialization["recovery_and_eligibility"] = perf_counter() - recovery_started
        session = ScreeningSession(backend=config.backend)
        server = None
        if eligible and not interrupted.is_set():
            server = session.verify_server(config.model, config.timeout)
            session.check_inputs(plan.requests.values())
        with log_path(database).open("a", encoding="utf-8", newline="\n") as file:
            log = ExecutionLog(file, experiment_id=config.name, input_sha256=plan.fingerprint, backend=config.backend,
                               concurrency=concurrency, started=started, started_utc=started_utc, server=server)
            initialized = finalized = perf_counter()
            stopped = False
            if eligible and not interrupted.is_set():
                size = min(concurrency, len(eligible))
                fixed_failures = len(plan.requests) - len(eligible) - accepted
                opening_pool = perf_counter()
                with session.connections(config.timeout, size) as connection, ThreadPoolExecutor(max_workers=size) as pool:
                    initialized = perf_counter()
                    initialization["connection_pool_and_executor"] = initialized - opening_pool
                    ready = deque(_Job(article, ordinal, 1 if last is None else last["attempt"] + 1, initialized)
                                  for ordinal, article, last in eligible)
                    stopped = _schedule(db, plan, session, connection, pool, size, ready, log, initialized,
                                        interrupted, on_attempt, accepted, fixed_failures)
                    finalized = perf_counter()
            accepted, failed, pending = print_status(db, config, elapsed=perf_counter() - started)
            print_usage(db, config.name)
            log.finish(initialized=initialized, finalized=finalized, eligible=len(eligible), accepted=accepted, failed=failed,
                       pending=pending, recovered=recovered, interrupted=interrupted.is_set(),
                       admission_stopped=stopped, initialization=initialization)
    if interrupted.is_set():
        print("Execution interrupted. Use resume to continue the saved experiment.", flush=True)
        return 130
    return 1 if failed or pending else 0


def export_results(db: sqlite3.Connection, names: list[str], output: Path, *, include_bibtex: bool = False) -> int:
    if len(set(names)) != len(names):
        raise ValueError("Choose each experiment once for export.")
    configs = [load_config(db, name) for name in names]
    require_same_backend(config.backend for config in configs)
    rows = []
    for config in configs:
        # Validate the current inputs against the experiment before joining local human labels.
        prepare(db, config, include_bibtex=include_bibtex)
        selected = selected_attempts(db, config.name)
        for article in store.sample_references(db, config.sample, experiment=config.name):
            article_id = article["article_id"]
            reference = reference_label(article_id, article["ScreenedDecision"], "screening")
            attempt = selected.get(article_id)
            row = dict(attempt) if attempt is not None else {"status": "pending", "attempt_count": 0}
            row.update(experiment_id=config.name, dataset=config.dataset, sample_id=config.sample, article_id=article_id,
                       prompt=config.prompt, model=config.model, primitive=config.primitive, threshold=config.threshold,
                       reference_decision=reference, selected_attempt=row.get("attempt"), backend=config.backend,
                       choice_options=config.choice_options if config.primitive == "choice" else None)
            if config.choice_options == 4:
                row["predicted_decision"] = None
            rows.append(row)
    with new_artifacts({output: csv_bytes(EXPORT_FIELDS, ([row.get(field) for field in EXPORT_FIELDS] for row in rows))}):
        pass
    return len(rows)
