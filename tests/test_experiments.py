import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from shutil import copyfile, copytree

import httpx
import pytest

from jev_screening import experiment_db, experiments
from jev_screening.cli import main
from scripts.sample_articles import main as sample

ORIGINAL = "Topic and eligibility.\r\n1. Check relevance.\r\n2. Check study type.\r\nMake a decision.\r\n"
ADAPTED = ORIGINAL.replace("Make a decision.", "Retain the article for full-text screening?")


def command(database, verb, *args):
    return main([verb, "--database", str(database), *args])


def sample_args(database, output, identifier="shared"):
    return ["--input", str(database), "--stratify-by", "screening", "--dataset", "TRUSTSE",
            "--size", "4", "--seed", "42", "--sample-id", identifier, "--require-complete-text",
            "--output", str(output)]


@pytest.fixture(scope="module")
def registered_sample(tmp_path_factory, research_schema):
    directory = tmp_path_factory.mktemp("registered-sample")
    database = directory / research_schema.name
    copyfile(research_schema, database)
    with closing(sqlite3.connect(database)) as db, db:
        db.executescript("""INSERT INTO Dataset VALUES ('trust', 'trustse'), ('elsewhere', 'OTHER');
            INSERT INTO Articles VALUES ('missing', 'trust', 'No abstract', NULL, 'Included', 'Included'),
                ('OUTSIDE', 'elsewhere', 'Other title', 'Other abstract', 'Excluded', 'Excluded');""")
        db.executemany('INSERT INTO Articles VALUES (?, ?, ?, ?, ?, ?)',
                       [(f"A{i}", "trust", f"Title {i}", f"Abstract {i}",
                         "Included" if i < 4 else "Excluded", "Excluded") for i in range(1, 7)])
    original = directory / "original.txt"
    adapted = directory / "adapted.txt"
    original.write_bytes(ORIGINAL.encode())
    adapted.write_bytes(ADAPTED.encode())
    output = directory / "sample.csv"
    assert sample(sample_args(database, output)) == 0
    assert command(database, "register-prompt", "--dataset", "TRUSTSE", "--prompt", "COT",
                   "--original", str(original), "--protocol", str(adapted)) == 0
    return database


@pytest.fixture
def database(registered_sample, tmp_path):
    copytree(registered_sample.parent, tmp_path, dirs_exist_ok=True)
    return tmp_path / registered_sample.name


def run(database, primitive="noul", name="experiment", *, dry=False, **options):
    args = {"dataset": "TRUSTSE", "sample": "shared", "prompt": "COT", **options}
    arguments = ["--name", name, "--primitive", primitive]
    for key, value in args.items():
        arguments.extend(("--" + key.replace("_", "-"), value))
    return command(database, "run", *arguments, *(["--dry-run"] if dry else []))


def records(database, query, params=()):
    with closing(sqlite3.connect(database)) as db:
        db.row_factory = sqlite3.Row
        return db.execute(query, params).fetchall()


def read_csv(output):
    with output.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def test_sampler_persists_existing_draw_and_complete_text_filter(database, tmp_path, capsys):
    _, rows = read_csv(tmp_path / "sample.csv")
    ids = [row["article_id"] for row in rows]
    assert len(set(ids)) == len(ids) == 4
    assert not {"missing", "OUTSIDE"} & set(ids)
    assert Counter(row["reference_decision"] for row in rows) == {"INCLUDE": 2, "EXCLUDE": 2}
    assert [row[0] for row in records(database, "SELECT article_id FROM jev_sample_articles ORDER BY ordinal")] == ids
    metadata = json.loads(records(database, "SELECT metadata_json FROM jev_samples")[0][0])
    assert metadata["incomplete_text_articles"] == 1
    assert metadata["seed"] == 42
    assert metadata["sample_id"] == "shared"
    assert command(database, "sample-status", "--sample", "shared") == 0
    assert "Screening labels: INCLUDE 2, EXCLUDE 2" in capsys.readouterr().out


def test_sampler_identity_and_artifact_conflicts_do_not_create_partial_samples(database, tmp_path):
    other = tmp_path / "other.csv"
    assert sample(sample_args(database, other)) == 1
    assert not other.exists()
    assert sample(sample_args(database, tmp_path / "sample.csv", "new-sample")) == 1
    assert [tuple(row) for row in records(database, "SELECT sample_id FROM jev_samples")] == [("shared",)]


def test_dry_runs_freeze_identical_articles_and_equivalent_payloads(database, capsys, tmp_path):
    assert run(database, name="E01", dry=True) == 0
    assert run(database, "choice", "Jev-Binary", dry=True) == 0
    captured = capsys.readouterr().out
    assert captured.count("Dry run validated 4 requests") == 2
    assert "Abstract 1" not in captured
    assert not records(database, "SELECT * FROM jev_attempts")
    with experiment_db.open_database(database) as db:
        plans = [experiments.prepare(db, experiments.load_config(db, name)) for name in ("E01", "Jev-Binary")]
        prompt = db.execute("SELECT * FROM jev_prompts").fetchone()
    assert prompt["original_text"] == ORIGINAL
    assert prompt["original_sha256"] == hashlib.sha256(ORIGINAL.encode()).hexdigest()
    assert prompt["adapted_sha256"] == hashlib.sha256(ADAPTED.encode()).hexdigest()
    assert tuple(plans[0].requests) == tuple(plans[1].requests)
    for article_id, noul_json in plans[0].requests.items():
        noul = json.loads(noul_json)
        choice = json.loads(plans[1].requests[article_id])
        for payload in (noul, choice):
            assert payload["state"] == {"title": f"Title {article_id[-1]}", "abstract": f"Abstract {article_id[-1]}"}
            assert set(payload) == {"state", "questions", "model", "provider"}
            assert payload["questions"]["screening"]["instructions"] == ADAPTED
        native = noul["questions"]["screening"]["criteria"]
        assert choice["questions"]["screening"]["criteria"] == {"INCLUDE": native["true"], "EXCLUDE": native["false"]}
    output = tmp_path / "pending.csv"
    assert command(database, "export", "--name", "E01", "--name", "Jev-Binary", "--output", str(output)) == 0
    header, rows = read_csv(output)
    assert header == list(experiments.EXPORT_FIELDS)
    assert len(rows) == 8 and all(row["status"] == "pending" and not row["predicted_decision"] for row in rows)
    assert [r["article_id"] for r in rows[:4]] == [r["article_id"] for r in rows[4:]]
    assert Counter(r["reference_decision"] for r in rows) == {"INCLUDE": 4, "EXCLUDE": 4}


def test_configuration_validation(database, capsys):
    for options, message in (
        ({"sample": "missing"}, "Unknown sample"),
        ({"dataset": "OTHER"}, "belongs to"),
        ({"prompt": "missing"}, "not registered"),
        ({"max_attempts": "0"}, "must be positive"),
    ):
        assert run(database, dry=True, **options) == 1, options
        assert message in capsys.readouterr().err, options
    assert not records(database, "SELECT * FROM jev_experiments")


def test_invalid_and_replaced_prompt_are_rejected(database, tmp_path, capsys):
    original, adapted = tmp_path / "original.txt", tmp_path / "adapted.txt"
    args = ("--dataset", "TRUSTSE", "--prompt", "COT", "--original", str(original), "--protocol", str(adapted))
    adapted.write_text("  ", encoding="utf-8")
    assert command(database, "register-prompt", *args) == 1
    assert "must contain screening instructions" in capsys.readouterr().err
    adapted.write_text("Unrelated criteria", encoding="utf-8")
    assert command(database, "register-prompt", *args) == 1
    assert "already registered with different text" in capsys.readouterr().err


@pytest.mark.parametrize("primitive, answer, threshold, decision, native, confidence", [
    ("noul", {"type": "noul", "noul": 0.49999999}, "0.5", "EXCLUDE", None, None),
    ("choice", {"type": "choice", "choice": "INCLUDE", "confidence": 0.42,
                "probabilities": {"INCLUDE": 0.62, "EXCLUDE": 0.38}}, "0.7", "EXCLUDE", "INCLUDE", "0.42"),
])
def test_execution_persists_each_native_result_and_raw_exchange_before_next_request(
    database, mock_openrouter, api_body, primitive, answer, threshold, decision, native, confidence,
):
    bodies = []
    response = json.dumps(api_body(answer)).encode()

    def handler(request):
        attempts = records(database, "SELECT * FROM jev_attempts")
        assert sum(row["status"] == "ok" for row in attempts) == len(bodies)
        assert [row["request_json"] for row in attempts if row["status"] == "running"] == [request.content]
        assert set(json.loads(request.content)["state"]) == {"title", "abstract"}
        bodies.append(request.content)
        return httpx.Response(200, content=response)

    mock_openrouter(handler)
    assert run(database, primitive, threshold=threshold) == 0
    rows = records(database, "SELECT * FROM jev_attempts ORDER BY rowid")
    assert len(rows) == len(bodies) == 4
    for row, body in zip(rows, bodies):
        assert row["request_json"] == body and row["response_json"] == response
        assert row["status"] == "ok" and row["predicted_decision"] == decision
        assert row["native_choice"] == native and row["native_confidence"] == confidence
        assert row["native_noul"] == ("0.49999999" if primitive == "noul" else None)
        assert (row["probability_include"], row["probability_exclude"]) == (
            ("0.49999999", "0.50000001") if primitive == "noul" else ("0.62", "0.38"))
        assert row["output_tokens"] == 0 and row["input_tokens"] == 475
        assert row["model_returned"] == "typesafe/jev-1.14-20261014"
        assert row["cost_usd"] == "0.00001995"


def test_resume_recovers_interrupted_attempt_without_repeating_success(database, mock_openrouter, api_body, monkeypatch):
    calls = []

    def handler(request):
        calls.append(request.content)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return httpx.Response(200, json=api_body({"type": "noul", "noul": 0.8}))

    mock_openrouter(handler)
    assert run(database) == 130
    assert [row[0] for row in records(database, "SELECT status FROM jev_attempts ORDER BY rowid")] == ["ok", "running"]
    assert command(database, "resume", "--name", "experiment") == 0
    assert len(calls) == 5 and calls.count(calls[0]) == 1 and calls[1] == calls[2]
    assert Counter(row[0] for row in records(database, "SELECT status FROM jev_attempts")) == {"ok": 4, "error": 1}
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert command(database, "resume", "--name", "experiment") == 0
    assert len(calls) == 5


def test_retries_transient_errors_and_keeps_failed_evidence(database, mock_openrouter, api_body, monkeypatch, tmp_path):
    count = 0
    pauses = []

    def handler(request):
        nonlocal count
        count += 1
        if count == 1:
            return httpx.Response(429, json={"error": {"message": "quota window"}})
        if count == 2:
            raise httpx.ConnectError("temporary", request=request)
        if count == 4:
            return httpx.Response(400, json={"error": {"message": "invalid input"}})
        return httpx.Response(200, json=api_body({"type": "noul", "noul": 0.8}))

    original_delay = experiments._retry_delay

    def retry_delay(attempt, outcome):
        pauses.append(original_delay(attempt, outcome))
        return 0

    monkeypatch.setattr(experiments, "_retry_delay", retry_delay)
    mock_openrouter(handler)
    assert run(database) == 1
    assert count == 6 and pauses == [1, 2]
    attempts = records(database, "SELECT status, retryable, predicted_decision, response_json FROM jev_attempts ORDER BY rowid")
    assert [tuple(row)[:3] for row in attempts[:4]] == [
        ("error", 1, None), ("error", 1, None), ("ok", 0, "INCLUDE"), ("error", 0, None)]
    assert json.loads(attempts[0]["response_json"]) == {"error": {"message": "quota window"}}
    assert command(database, "resume", "--name", "experiment") == 1
    assert count == 6
    assert run(database, "choice", "pending", dry=True) == 0
    output = tmp_path / "both.csv"
    assert command(database, "export", "--name", "experiment", "--name", "pending", "--output", str(output)) == 0
    _, rows = read_csv(output)
    assert len(rows) == 8
    [failed] = [row for row in rows if row["status"] == "error"]
    assert failed["error_message"] == "OpenRouter returned HTTP 400."
    assert failed["predicted_decision"] == "" and failed["reference_decision"] in ("INCLUDE", "EXCLUDE")
    assert command(database, "export", "--name", "experiment", "--output", str(output)) == 1


def test_retry_limit_is_persisted_across_resumption(database, mock_openrouter, monkeypatch):
    monkeypatch.setattr(experiments, "_retry_delay", lambda *_: 0)
    mock_openrouter(lambda request: httpx.Response(503, json={"error": {"message": "service unavailable"}}))
    assert run(database, max_attempts="2") == 1
    assert command(database, "resume", "--name", "experiment") == 1
    assert [row[0] for row in records(database, "SELECT count(*) FROM jev_attempts GROUP BY article_id")] == [2] * 4
    assert all(row[0] is None for row in records(database, "SELECT predicted_decision FROM jev_attempts"))


def test_auth_failure_stops_after_one_request(database, mock_openrouter):
    mock_openrouter(lambda request: httpx.Response(401, json={"error": {"message": "access denied"}}))
    assert run(database) == 1
    assert [tuple(row) for row in records(database, "SELECT status, retryable FROM jev_attempts")] == [("error", 0)]


@pytest.fixture
def resume_after_edit(database, tmp_path, capsys):
    assert run(database, dry=True) == 0

    def check(statement, expected_error, parameters=()):
        edited = tmp_path / "edited.sqlite"
        copyfile(database, edited)
        with experiment_db.open_database(edited) as db:
            db.execute(statement, parameters)
        assert command(edited, "resume", "--name", "experiment", "--dry-run") == 1, statement
        assert expected_error in capsys.readouterr().err, statement
        assert not records(edited, "SELECT * FROM jev_attempts"), statement

    return check


def test_resume_rejects_mutated_effective_inputs(resume_after_edit):
    for statement, parameters in (
        ("UPDATE Articles SET Abstract = 'Edited' WHERE Key IN (SELECT article_id FROM jev_sample_articles)", ()),
        ("""UPDATE jev_sample_articles SET article_id = (SELECT Key FROM Articles
            WHERE DatasetID = 'trust' AND Key != 'missing' AND Key NOT IN (SELECT article_id FROM jev_sample_articles)
            LIMIT 1) WHERE ordinal = 1""", ()),
        ("UPDATE jev_prompts SET instructions = 'Changed', adapted_sha256 = ?",
         (hashlib.sha256(b"Changed").hexdigest(),)),
        ("UPDATE jev_experiments SET threshold = '0.1'", ()),
    ):
        resume_after_edit(statement, "changed configuration, sample, articles, or prompt", parameters)


def test_live_execution_lock_rejects_a_second_executor(database, mock_openrouter, capsys):
    mock_openrouter(lambda request: pytest.fail("Second executor sent a request"))
    with experiments.execution_lock(database):
        assert run(database) == 1
    assert "Cannot acquire the experiment execution lock" in capsys.readouterr().err
    assert not records(database, "SELECT * FROM jev_attempts")


def test_resume_rejects_invalid_registered_inputs(resume_after_edit):
    for statement, message in (
        ("DELETE FROM jev_sample_articles WHERE ordinal = 1", "invalid membership count"),
        ("UPDATE Articles SET DatasetID = 'elsewhere' WHERE Key IN (SELECT article_id FROM jev_sample_articles)",
         "no longer belongs to the sample dataset"),
        ("UPDATE Articles SET Abstract = NULL WHERE Key IN (SELECT article_id FROM jev_sample_articles)",
         "must have a title and an abstract"),
        ("UPDATE jev_prompts SET instructions = 'Edited outside the registry'", "invalid or changed instructions"),
    ):
        resume_after_edit(statement, message)


def test_invalid_native_answer_is_saved_without_a_prediction(database, mock_openrouter, api_body):
    answer = {"type": "choice", "choice": "EXCLUDE", "confidence": 0.4,
              "probabilities": {"INCLUDE": 0.7, "EXCLUDE": 0.3}}
    body = api_body(answer)
    mock_openrouter(lambda request: httpx.Response(200, json=body))
    assert run(database, "choice") == 1
    attempts = records(database, "SELECT * FROM jev_attempts")
    assert len(attempts) == 4
    for attempt in attempts:
        assert attempt["status"] == "error" and attempt["retryable"] == 0
        assert attempt["predicted_decision"] is None and attempt["native_choice"] is None
        assert json.loads(attempt["response_json"]) == body


def test_mock_experiment_freezes_backend_and_exports_native_probabilities(database, tmp_path):
    assert run(database, "choice", "live-plan", dry=True) == 0
    args = ("--dataset", "TRUSTSE", "--sample", "shared", "--prompt", "COT", "--primitive", "choice", "--mock")
    assert command(database, "run", "--name", "live-plan", *args) == 1
    assert not records(database, "SELECT * FROM jev_attempts")
    assert command(database, "run", "--name", "mock-plan", *args, "--dry-run") == 0
    assert command(database, "resume", "--name", "mock-plan") == 0
    assert command(database, "resume", "--name", "mock-plan") == 0
    run_rows = records(database, "SELECT experiment_id, backend, choice_options FROM jev_experiments ORDER BY experiment_id")
    assert [tuple(row) for row in run_rows] == [("live-plan", "openrouter", 2), ("mock-plan", "mock", 4)]
    attempts = records(database, "SELECT status, provider, request_json, probability_maybe_include FROM jev_attempts")
    assert len(attempts) == 4
    for row in attempts:
        assert row["status"] == "ok" and row["provider"] == "MockJev"
        criteria = json.loads(row["request_json"])["questions"]["screening"]["criteria"]
        assert set(criteria) == {"INCLUDE", "EXCLUDE", "MAYBE_INCLUDE", "MAYBE_EXCLUDE"}
        assert row["probability_maybe_include"] is not None
    output = tmp_path / "mock.csv"
    assert command(database, "export", "--name", "mock-plan", "--output", str(output)) == 0
    _, rows = read_csv(output)
    assert len(rows) == 4
    assert all(row["backend"] == "mock" and row["cost_usd"] == "0" and row["native_choice"] for row in rows)
    assert all(row["choice_options"] == "4" and not row["predicted_decision"] for row in rows)


def test_bibtex_variant_preserves_prompt_and_article_text_and_requires_explicit_resume(database, tmp_path):
    entry = '@article{paper, title = "Sample paper", year = "2026"}'
    with experiment_db.open_database(database) as db:
        db.execute("ALTER TABLE Articles ADD COLUMN Bibtex TEXT")
        members = [row["article_id"] for row in experiment_db.sample_references(db, "shared")]
        db.executemany("UPDATE Articles SET Bibtex=? WHERE Key=?",
                       zip((f'"{entry}"', '"nan"', None, entry), members))
        refs = [(row["article_id"], experiment_db.REFERENCE_LABELS[row["ScreenedDecision"]])
                for row in experiment_db.sample_references(db, "shared")]
        with experiment_db.transaction(db):
            experiment_db.register_sample(db, "shared-with-bibtex", refs,
                                          {"dataset": "TRUSTSE", "stratify_by": "screening", "actual_size": len(refs)})
    options = ("--dataset", "TRUSTSE", "--sample", "shared-with-bibtex", "--prompt", "COT", "--primitive", "choice", "--mock")
    assert command(database, "run", "--name", "baseline", *options, "--dry-run") == 0
    assert command(database, "run", "--name", "bibtex", *options, "--include-bibtex", "--dry-run") == 0
    assert command(database, "resume", "--name", "bibtex") == 1
    assert not records(database, "SELECT * FROM jev_attempts")
    assert command(database, "resume", "--name", "bibtex", "--include-bibtex") == 0
    assert command(database, "resume", "--name", "bibtex", "--include-bibtex") == 0
    with experiment_db.open_database(database) as db:
        baseline = experiments.prepare(db, experiments.load_config(db, "baseline"))
        attempts = experiments.selected_attempts(db, "bibtex")
    assert attempts.keys() == baseline.requests.keys()
    for article, attempt in attempts.items():
        request = json.loads(attempt["request_json"])
        assert attempt["provider"] == "MockJev" and attempt["attempt_count"] == 1
        assert request["state"].pop("bibtex", None) == (entry if article in (members[0], members[3]) else None)
        assert request == json.loads(baseline.requests[article])
    output = tmp_path / "bibtex.csv"
    assert command(database, "export", "--name", "bibtex", "--include-bibtex", "--output", str(output)) == 0
    assert len(read_csv(output)[1]) == 4


def test_bibtex_state_rejects_a_non_bibliographic_value():
    with pytest.raises(ValueError, match="Expected a BibTeX entry"):
        experiments.article_bibtex("Unsupported database value")


KEV_RUN = "jaredpalmer/kev-4b@" + "c" * 40


def kev_server(served=KEV_RUN):
    posted = []

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"name": "kev-latest", "run": served, "dtype": "bf16"}]})
        assert request.method == "POST" and request.url.path == "/v1/systemone"
        posted.append(request.content)
        answer = {"type": "choice", "choice": "EXCLUDE", "confidence": 0.5,
                  "probabilities": {"INCLUDE": 0.25, "EXCLUDE": 0.75}}
        return httpx.Response(200, headers={"x-typesafe-request-id": f"kev-{len(posted)}"}, json={
            "model": json.loads(request.content)["model"], "answers": {"screening": answer},
            "usage": {"input_tokens": 40, "output_tokens": 0}, "latency_ms": 3.5})

    return handler, posted


def kev_run(database, name="Kev-Binary", model=KEV_RUN):
    return command(database, "run", "--name", name, "--dataset", "TRUSTSE", "--sample", "shared", "--prompt", "COT",
                   "--primitive", "choice", "--kev", "--model", model, "--concurrency", "2")


def test_kev_experiment_sends_the_jev_payload_and_records_the_served_run(database, mock_openrouter):
    from jev_screening.execution_log import log_path

    handler, posted = kev_server()
    mock_openrouter(handler)
    assert run(database, "choice", "Jev-Binary", dry=True) == 0
    assert kev_run(database) == 0
    with experiment_db.open_database(database) as db:
        jev = experiments.prepare(db, experiments.load_config(db, "Jev-Binary"))
        kev = experiments.prepare(db, experiments.load_config(db, "Kev-Binary"))
    assert kev.config.backend == "kev" and kev.config.model == KEV_RUN
    assert sorted(posted) == sorted(kev.requests.values())
    for article_id, request in kev.requests.items():
        # Only the pinned model differs from the OpenRouter request for the same article.
        assert {**json.loads(request), "model": None} == {**json.loads(jev.requests[article_id]), "model": None}
    attempts = records(database, "SELECT * FROM jev_attempts WHERE experiment_id = 'Kev-Binary'")
    assert len(attempts) == 4
    assert {(row["status"], row["model_returned"], row["provider"], row["cost_usd"]) for row in attempts} == {
        ("ok", KEV_RUN, None, None)}
    assert sorted(row["response_id"] for row in attempts) == ["kev-1", "kev-2", "kev-3", "kev-4"]
    events = [json.loads(line) for line in log_path(database).read_text(encoding="utf-8").splitlines()]
    started, = (event for event in events if event["event"] == "session_started")
    assert started["backend"] == "kev" and started["server"] == {"run": KEV_RUN, "dtype": "bf16"}


def test_kev_experiment_refuses_a_server_with_another_run(database, mock_openrouter, capsys):
    handler, posted = kev_server(served="jaredpalmer/kev-27b@" + "f" * 40)
    mock_openrouter(handler)
    assert kev_run(database) == 1
    assert "not the requested" in capsys.readouterr().err
    assert not posted
    assert not records(database, "SELECT * FROM jev_attempts")


def test_kev_and_openrouter_runs_cannot_share_an_experiment(database, mock_openrouter, capsys):
    handler, _ = kev_server()
    mock_openrouter(handler)
    assert run(database, "choice", "Shared", dry=True) == 0
    assert kev_run(database, "Shared") == 1
    assert "changed configuration" in capsys.readouterr().err
