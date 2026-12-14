import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from shutil import copyfile

import pytest

from jev_screening import client, evaluation_reports as reports, experiment_db as store, experiments
from jev_screening.cli import main

LABELS = ("Included", "Excluded", "Excluded", "Included", "Included", "Excluded")


@pytest.fixture(scope="module")
def evaluated_population(research_schema, tmp_path_factory):
    directory = tmp_path_factory.mktemp("evaluated-population")
    research_database = directory / research_schema.name
    copyfile(research_schema, research_database)
    protocol = directory / "protocol.txt"
    protocol.write_text("Apply the screening protocol.", encoding="utf-8")
    with store.open_database(research_database) as db:
        with store.transaction(db):
            db.execute("INSERT INTO Dataset VALUES ('trust', 'TRUSTSE')")
            db.executemany("INSERT INTO Articles VALUES (?, 'trust', ?, ?, ?, ?)",
                           [(f"A{i}", f"Étude {i}", f"Abstract {i}", label, label) for i, label in enumerate(LABELS, 1)])
            for sample, labels in (("shared", LABELS), ("other", LABELS[:5])):
                store.register_sample(db, sample, [(f"A{i}", store.REFERENCE_LABELS[label])
                                                   for i, label in enumerate(labels, 1)],
                                      {"dataset": "TRUSTSE", "stratify_by": "screening", "actual_size": len(labels)})
        store.register_prompt(db, "TRUSTSE", "COT", protocol, protocol)
        for name, primitive, options, sample in (("N", "noul", 2, "shared"), ("B", "choice", 2, "shared"),
                                                  ("F", "choice", 4, "shared"), ("other", "noul", 2, "other")):
            experiments.prepare(db, experiments.Config(name, "TRUSTSE", sample, "COT", primitive=primitive,
                                                       threshold=Decimal("0.99"), choice_options=options, backend="mock"))
        four_way = [
            ("INCLUDE", ".40", ".20", ".25", ".15", ".19"),
            ("EXCLUDE", ".20", ".40", ".25", ".15", ".212"),
            ("MAYBE_INCLUDE", "0", "0", "1", "0", "1"),
            ("MAYBE_EXCLUDE", "0", "0", "0", "1", "1"),
            ("EXCLUDE", ".05", ".85", ".07", ".03", ".8"),
            ("INCLUDE", ".70", ".10", ".10", ".10", ".6"),
        ]
        with store.transaction(db):
            for i, (noul, binary) in enumerate(zip((".95", ".05", ".8", ".2", ".75", ".5"),
                                                   (".95", ".1", ".1", ".1", ".7", ".7")), 1):
                _attempt(db, "N", i, noul, native_noul=noul)
                _attempt(db, "B", i, binary, native_choice="INCLUDE" if Decimal(binary) >= Decimal(".5") else "EXCLUDE",
                         native_confidence={1: ".885", 2: ".7849"}.get(i))
            for i, (choice, include, exclude, maybe_inc, maybe_exc, confidence) in enumerate(four_way, 1):
                _attempt(db, "F", i, include, exclude=exclude, maybe_include=maybe_inc, maybe_exclude=maybe_exc,
                         native_choice=choice, native_confidence=confidence)
    return research_database


@pytest.fixture
def database(evaluated_population, tmp_path):
    path = tmp_path / evaluated_population.name
    copyfile(evaluated_population, path)
    return path


def _attempt(db, experiment, index, include, *, exclude=None, native_noul=None, native_choice=None,
             native_confidence=None, maybe_include=None, maybe_exclude=None):
    db.execute("""INSERT INTO jev_attempts (experiment_id, article_id, attempt, timestamp_utc, status, request_json,
        native_noul, native_choice, native_confidence, probability_include, probability_exclude,
        probability_maybe_include, probability_maybe_exclude, predicted_decision)
        VALUES (?, ?, 1, '2026-01-01', 'ok', x'7B7D', ?, ?, ?, ?, ?, ?, ?, 'EXCLUDE')""",
        (experiment, f"A{index}", native_noul, native_choice, native_confidence, include,
         exclude if exclude is not None else str(1 - Decimal(include)), maybe_include, maybe_exclude))


def _command(database, verb, *args):
    return main([verb, "--database", str(database), *args])


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_evaluate_preserves_rows_and_uses_fixed_boundary_for_both_primitives(database):
    original = database.read_bytes()
    with store.open_database(database, writable=False) as db:
        binary = reports.evaluate(db, "B", Decimal(".6"))
        noul = reports.evaluate(db, "N", Decimal(".6"))
        baseline = reports.evaluate(db, "N", Decimal("0"))
    assert database.read_bytes() == original
    assert noul.summary["predictions_sha256"] == baseline.summary["predictions_sha256"]
    assert noul.summary["references_sha256"] == baseline.summary["references_sha256"]
    assert noul.summary["N"] == 6 and noul.summary["N_classified"] == 4
    assert {k: noul.summary[k] for k in reports.CONFUSION_FIELDS} == {
        "TP": 1, "TN": 1, "FP": 1, "FN": 1, "UK": 2, "UK_POS": 1, "UK_NEG": 1}
    assert baseline.summary["UK"] == 0
    assert noul.articles[0]["derived_confidence"] == binary.articles[0]["derived_confidence"] == Decimal("0.9")
    assert noul.articles[0]["binary_decision"] == binary.articles[0]["binary_decision"] == "INCLUDE"
    assert binary.articles[0]["confidence_discrepancy"] is False
    assert binary.articles[0]["native_confidence_gap"] == Decimal(".015")
    assert binary.articles[1]["confidence_discrepancy"] is True
    assert binary.articles[1]["native_confidence_gap"] == Decimal(".0151")
    assert binary.articles[1]["probability_include"] == ".1"
    assert binary.articles[1]["native_confidence"] == ".7849"
    assert binary.articles[1]["confusion_category"] == "TN"
    assert binary.articles[2]["native_confidence"] is None
    assert binary.summary["N_confidence_discrepancies"] == 1


def test_four_way_choice_preserves_native_evidence_and_counts_both_abstention_types(database, tmp_path, capsys):
    original = database.read_bytes()
    with store.open_database(database, writable=False) as db:
        native = reports.evaluate(db, "F")
        sweep = [reports.evaluate(db, "F", Decimal(cutoff)) for cutoff in ("0", ".2", ".4", ".6", ".8", "1")]
    assert native.summary["evaluation_policy"] == "native_categorical"
    assert sweep[0].summary["evaluation_policy"] == "confidence_categorical"
    assert [row["screening_decision"] for row in native.articles] == [row["screening_decision"] for row in sweep[0].articles]
    assert [row["screening_decision"] for row in native.articles] == ["INCLUDE", "EXCLUDE", "UK", "UK", "EXCLUDE", "INCLUDE"]
    assert all(row["binary_decision"] is None for row in native.articles)
    assert native.summary["MI_NEG"] == native.summary["ME_POS"] == 1
    assert native.summary["LOW_CONF_INCLUDE"] == native.summary["LOW_CONF_EXCLUDE"] == 0
    assert native.articles[0]["native_confidence_gap"] == Decimal(".01")
    assert native.articles[1]["native_confidence_gap"] == Decimal(".012")
    assert native.articles[1]["native_confidence"] == ".212"
    assert native.articles[1]["confusion_category"] == "TN" and native.summary["N_confidence_discrepancies"] == 1
    for report in sweep:
        summary = report.summary
        assert summary["N"] == 6 and summary["N_positive"] == summary["N_negative"] == 3
        for suffix in ("POS", "NEG"):
            assert summary[f"UK_{suffix}"] == sum(summary[f"{reason}_{suffix}"]
                                                   for reason in ("MI", "ME", "LOW_CONF_INCLUDE", "LOW_CONF_EXCLUDE"))
        assert summary["UK"] == summary["UK_POS"] + summary["UK_NEG"]
    for before, after in zip(sweep, sweep[1:]):
        assert before.summary["UK"] <= after.summary["UK"]
        assert before.summary["workload"] <= after.summary["workload"]
        assert before.summary["FN"] >= after.summary["FN"]
    assert native.summary["retention_recall"] == pytest.approx(2/3)
    assert sweep[-1].summary["retention_recall"] == sweep[-1].summary["workload"] == 1
    assert sweep[-1].summary["coverage"] == 0 and sweep[-1].summary["MCC"] is None

    output = tmp_path / "comparison"
    assert _command(database, "compare", "--experiments", "N", "F", "--output", str(output), "--include-text") == 0
    assert "Warning: Four-way Choice confidence differences above 0.0116667" in capsys.readouterr().out
    pairs = _csv(output / "paired.csv")
    assert all(row["binary_agreement"] == row["second_binary_decision"] == "" for row in pairs)
    assert pairs[2]["second_native_choice"] == "MAYBE_INCLUDE" and pairs[2]["second_probability_maybe_include"] == "1"
    assert pairs[2]["second_abstention_reason"] == "NATIVE_MAYBE_INCLUDE"
    transitions = _csv(output / "transitions.csv")
    assert len(transitions) == 18
    assert sum(int(row["count"]) for row in transitions if row["reference_decision"] == "INCLUDE") == 3
    assert sum(int(row["count"]) for row in transitions if row["reference_decision"] == "EXCLUDE") == 3
    assert next(row["count"] for row in transitions if row["reference_decision"] == "INCLUDE"
                and row["first_screening_decision"] == "EXCLUDE" and row["second_screening_decision"] == "UK") == "1"
    categories = {row["native_choice"]: row for row in _csv(output / "native-categories.csv")}
    assert categories["MAYBE_INCLUDE"]["human_include_proportion"] == "0.0"
    assert categories["MAYBE_EXCLUDE"]["human_include_proportion"] == "1.0"
    assert any(row["group"] == "native_choice" and row["label"] == "MAYBE_INCLUDE" and row["mean"] == "1"
               for row in _csv(output / "confidence.csv"))
    errors = _csv(output / "baseline-errors.csv")
    assert {row["article_id"] for row in errors} == {"A3", "A4", "A6"} and errors[0]["abstract"] == "Abstract 3"
    raw = tmp_path / "raw.csv"
    assert _command(database, "export", "--name", "F", "--output", str(raw)) == 0
    rows = _csv(raw)
    assert Counter(row["native_choice"] for row in rows) == {"INCLUDE": 2, "EXCLUDE": 2, "MAYBE_INCLUDE": 1, "MAYBE_EXCLUDE": 1}
    assert rows[0]["probability_maybe_include"] == ".25" and rows[3]["probability_maybe_exclude"] == "1"
    assert database.read_bytes() == original


def test_later_failed_attempt_does_not_supersede_accepted_prediction(database, tmp_path, monkeypatch):
    with store.open_database(database) as db:
        before = reports.evaluate(db, "N", Decimal(".6"))
        db.execute("""INSERT INTO jev_attempts
            (experiment_id, article_id, attempt, timestamp_utc, status, retryable, error_message, request_json)
            VALUES ('N', 'A1', 2, '2026-01-02', 'error', 1, 'HTTP 503', x'7B7D')""")
        after = reports.evaluate(db, "N", Decimal(".6"))
        assert experiments.print_status(db, experiments.load_config(db, "N")) == (6, 0, 0)
    assert before.summary == after.summary
    first = after.articles[0]
    assert (first["selected_attempt"], first["attempt_count"], first["confusion_category"]) == (1, 2, "TP")
    monkeypatch.setattr(client, "submit", lambda *a, **k: pytest.fail("An accepted prediction was retried"))
    assert _command(database, "resume", "--name", "N") == 0
    raw = tmp_path / "raw.csv"
    assert _command(database, "export", "--name", "N", "--output", str(raw)) == 0
    row = _csv(raw)[0]
    assert (row["status"], row["selected_attempt"], row["attempt_count"], row["native_noul"]) == ("ok", "1", "2", ".95")


def test_reports_and_exports_refuse_mixed_backends(database, tmp_path, capsys):
    with store.open_database(database) as db:
        experiments.prepare(db, experiments.Config("L", "TRUSTSE", "shared", "COT"))
        _attempt(db, "L", 1, ".95", native_noul=".95")
        live = reports.evaluate(db, "L", Decimal("0"))
        mock = reports.evaluate(db, "N", Decimal("0"))
    assert live.articles[0]["backend"] == "openrouter" and mock.articles[0]["backend"] == "mock"
    with pytest.raises(ValueError, match="different backends"):
        reports.compare(live, mock)
    output = tmp_path / "mixed"
    for args in (("evaluate", "--experiment", "N", "--experiment", "L"), ("compare", "--experiments", "N", "L")):
        assert _command(database, *args, "--allow-partial", "--output", str(output)) == 1
        assert "different backends (MockJev, OpenRouter, Kev) require separate" in capsys.readouterr().err
        assert not output.exists()
    assert _command(database, "export", "--name", "N", "--name", "L", "--output", str(output)) == 1
    assert "different backends (MockJev, OpenRouter, Kev) require separate" in capsys.readouterr().err
    assert not output.exists()


def test_cli_export_comparison_has_valid_reference_pairs_without_network(database, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(client, "submit", lambda *a, **k: pytest.fail("Evaluation contacted the API"))
    output = tmp_path / "comparison"
    assert _command(database, "compare", "--experiments", "N", "B", "--confidence-threshold", "0.6",
                    "--output", str(output), "--include-text") == 0
    summary, articles, paired = [_csv(output / file) for file in ("summary.csv", "articles.csv", "paired.csv")]
    assert len(summary) == 2 and len(articles) == 12 and len(paired) == 6
    assert (output / "articles.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert articles[0]["title"] == "Étude 1" and articles[0]["abstract"] == "Abstract 1"
    assert tuple(summary[0]) == reports.SUMMARY_FIELDS and tuple(paired[0]) == reports.PAIRED_FIELDS
    snapshot = {f"A{i}": raw for i, raw in enumerate(LABELS, 1)}
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("ascii")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    assert all(row["reference_source"] == "Articles.ScreenedDecision" and row["references_sha256"] == fingerprint
               for row in summary + articles + paired)
    assert all(row["backend"] == "mock" and row["reference_decision_raw"] == snapshot[row["article_id"]]
               and row["reference_decision"] == store.REFERENCE_LABELS[row["reference_decision_raw"]]
               for row in articles + paired)
    assert all(row["selected_attempt"] == row["attempt_count"] == "1" for row in articles)
    assert paired[2]["reference_decision"] == "EXCLUDE" and paired[2]["binary_agreement"] == "False"
    assert paired[0]["binary_agreement"] == "True" and paired[0]["screening_agreement"] == "True"
    printed = capsys.readouterr().out
    assert "MockJev scores are synthetic" in printed
    assert "Warning: Binary Choice confidence differences above 0.015" in printed
    original = (output / "paired.csv").read_bytes()
    assert _command(database, "compare", "--experiments", "N", "B", "--output", str(output)) == 1
    assert (output / "paired.csv").read_bytes() == original


def test_partial_evaluation_distinguishes_failed_pending_invalid_and_reference_errors(database, tmp_path, capsys):
    with store.open_database(database) as db:
        # Historical compatibility mode still exposes missing labels in the current research tables.
        metadata = json.loads(store.sample_record(db, "shared")["metadata_json"])
        del metadata["reference_snapshot"]
        db.execute("UPDATE jev_samples SET metadata_json=? WHERE sample_id='shared'", (json.dumps(metadata),))
        db.execute("DELETE FROM jev_attempts WHERE experiment_id = 'N' AND article_id = 'A1'")
        db.execute("UPDATE jev_attempts SET status = 'error', predicted_decision = NULL, error_message = 'HTTP 400' "
                   "WHERE experiment_id = 'N' AND article_id = 'A2'")
        db.execute("UPDATE jev_attempts SET native_noul = 'NaN' WHERE experiment_id = 'N' AND article_id = 'A3'")
        db.execute("UPDATE Articles SET ScreenedDecision = NULL WHERE Key IN ('A2', 'A4')")
    output = tmp_path / "partial"
    args = ("--experiment", "N", "--output", str(output))
    assert _command(database, "evaluate", *args) == 1
    assert not output.exists()
    error = capsys.readouterr().err
    assert "2/6 evaluated, 4 distinct unevaluated articles" in error
    assert "1 failed, 1 pending, 1 invalid, 2 missing or invalid references, counts may overlap" in error
    assert _command(database, "evaluate", *args, "--allow-partial") == 0
    row, = _csv(output / "summary.csv")
    assert row["evaluation_status"] == "partial" and row["N"] == "2"
    assert int(row["N_expected"]) == int(row["N"]) + int(row["N_unevaluated"]) == 6
    assert row["N_missing_reference"] == "2" and row["N_unevaluated"] == "4"
    assert row["N_valid_predictions"] == "3" and row["N_retained_without_valid_prediction"] == "3"
    assert row["N_automatic_exclusions"] == row["N_automatic_exclusions_without_reference"] == "1"
    assert float(row["execution_coverage"]) == pytest.approx(.5)
    assert float(row["corpus_work_saved"]) == pytest.approx(1 / 6)
    assert float(row["corpus_workload"]) == pytest.approx(5 / 6)
    assert row["work_saved"] == "0.0"
    printed = capsys.readouterr().out
    assert row["MCC"] == "" and "N/A" in printed
    assert "N_missing_reference can overlap" in printed
    details = _csv(output / "articles.csv")
    assert "title" not in details[0]
    assert [row["evaluation_status"] for row in details[:4]] == ["pending", "failed", "invalid", "missing_reference"]
    assert all(not row["confusion_category"] and not row["screening_decision"] for row in details[:4])
    assert [row["operational_decision"] for row in details[:4]] == ["RETAIN", "RETAIN", "RETAIN", "EXCLUDE"]
    assert details[1]["error_message"].startswith("HTTP 400")
    assert details[1]["reference_decision_raw"] == details[3]["reference_decision_raw"] == ""
    assert all(detail["references_sha256"] == row["references_sha256"] for detail in details)


def test_compare_requires_matching_article_ids_even_when_partial_evaluation_allowed(database, capsys):
    assert _command(database, "compare", "--experiments", "N", "other", "--allow-partial") == 1
    assert "exactly the same article IDs" in capsys.readouterr().err


def test_compare_rejects_incompatible_prompt_model_or_dataset(database):
    with store.open_database(database, writable=False) as db:
        baseline, four = (reports.evaluate(db, name) for name in ("N", "F"))
    for field, value in (
        ("model", "typesafe/jev-1.15"), ("prompt", "SELECTION"),
        ("prompt_sha256", "different"), ("dataset", "another"),
    ):
        incompatible = replace(four, summary={**four.summary, field: value})
        with pytest.raises(ValueError, match=f"matching {field}"):
            reports.compare(baseline, incompatible)


def test_compare_rejects_different_returned_builds(database):
    with store.open_database(database, writable=False) as db:
        baseline, four = (reports.evaluate(db, name) for name in ("N", "F"))
    for left, right in zip(baseline.articles, four.articles):
        left["model_returned"] = "typesafe/jev-1.14-20261014"
        right["model_returned"] = "typesafe/jev-1.14-20261130"
    with pytest.raises(ValueError, match="common returned model build"):
        reports.compare(baseline, four)


def test_four_way_invalid_native_choice_is_counted_as_unevaluated(database):
    with store.open_database(database) as db:
        db.execute("UPDATE jev_attempts SET native_choice = 'EXCLUDE' WHERE experiment_id = 'F' AND article_id = 'A1'")
        report = reports.evaluate(db, "F", Decimal(".4"))
    assert report.summary["N_unevaluated"] == report.summary["N_invalid"] == 1
    row = report.articles[0]
    assert row["native_choice"] == "EXCLUDE" and row["execution_status"] == "ok"
    assert "highest probability" in row["error_message"] and "confusion_category" not in row


@pytest.fixture
def prompt_runs(database, evaluated_population, tmp_path):
    adapted = tmp_path / "adapted.txt"
    adapted.write_text("Apply the revised screening instructions.\n", encoding="utf-8")
    with store.open_database(database) as db:
        store.register_prompt(db, "TRUSTSE", "REL", evaluated_population.with_name("protocol.txt"), adapted)
    for name, prompt in (("parent", "COT"), ("treatment", "REL")):
        assert _command(database, "run", "--name", name, "--dataset", "TRUSTSE", "--sample", "shared",
                        "--prompt", prompt, "--primitive", "choice", "--choice-options", "2", "--mock") == 0
    return database


def test_prompt_comparison_is_opt_in_and_exports_validated_diff(prompt_runs, tmp_path, capsys):
    original = prompt_runs.read_bytes()
    args = ("--experiments", "parent", "treatment")
    assert _command(prompt_runs, "compare", *args) == 1
    assert "matching prompt" in capsys.readouterr().err
    output = tmp_path / "prompt-effect"
    assert _command(prompt_runs, "compare", *args, "--prompt-comparison", "--output", str(output)) == 0
    assert prompt_runs.read_bytes() == original
    diff = (output / "prompt-diff.txt").read_text(encoding="utf-8")
    assert "--- COT" in diff and "+++ REL" in diff
    assert "-Apply the screening protocol." in diff and "+Apply the revised screening instructions." in diff
    for filename, count in (("paired.csv", 6), ("transitions.csv", 18)):
        rows = _csv(output / filename)
        assert len(rows) == count
        assert all(row["comparison_mode"] == "prompt" and row["first_prompt"] == "COT" and row["second_prompt"] == "REL"
                   and row["first_prompt_sha256"] != row["second_prompt_sha256"] for row in rows)


def test_controlled_prompt_comparison_rejects_unintended_request_changes(prompt_runs):
    with store.open_database(prompt_runs, writable=False) as db:
        parent, treatment = [reports.evaluate(db, name, include_requests=True) for name in ("parent", "treatment")]
    requests = treatment.evidence.requests
    original = requests["A1"]
    for path, value, match in (
        (("state", "abstract"), "Different abstract", "difference beyond instructions"),
        (("questions", "screening", "criteria", "INCLUDE"), "Different native outcome", "difference beyond instructions"),
        (("provider", "allow_fallbacks"), True, "difference beyond instructions"),
        (("questions", "screening", "instructions"), "Unregistered instructions", "registered prompt"),
    ):
        body = json.loads(original)
        target = body
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        mutated = replace(treatment, evidence=replace(treatment.evidence, requests=requests | {"A1": json.dumps(body).encode()}))
        with pytest.raises(ValueError, match=match):
            reports.compare(parent, mutated, prompt_comparison=True)


def test_prompt_comparison_requires_matching_experiment_settings(prompt_runs):
    with store.open_database(prompt_runs, writable=False) as db:
        parent, treatment = [reports.evaluate(db, name, include_requests=True) for name in ("parent", "treatment")]
    for changes, error in (
        ({"primitive": "noul"}, "same primitive"),
        ({"choice_options": 4}, "Choice options"),
        ({"max_attempts": 1}, "matching saved experiment settings"),
    ):
        config = replace(treatment.evidence.config, **changes)
        mutated = replace(treatment, evidence=replace(treatment.evidence, config=config))
        with pytest.raises(ValueError, match=error):
            reports.compare(parent, mutated, prompt_comparison=True)


def test_controlled_prompt_comparison_requires_verified_common_build(prompt_runs):
    with store.open_database(prompt_runs) as db:
        parent = reports.evaluate(db, "parent", include_requests=True)
        for build in (None, "typesafe/jev-1.14-20261014"):
            db.execute("UPDATE jev_attempts SET model_returned=? WHERE experiment_id='treatment' AND article_id='A1'", (build,))
            treatment = reports.evaluate(db, "treatment", include_requests=True)
            with pytest.raises(ValueError, match="common returned model build"):
                reports.compare(parent, treatment, prompt_comparison=True)


def test_paired_counts_cover_disagreement_correctness_and_unknowns():
    pairs = [("INCLUDE", "INCLUDE"), ("EXCLUDE", "EXCLUDE"), ("INCLUDE", "EXCLUDE"), ("EXCLUDE", "INCLUDE"),
             ("UK", "UK"), ("UK", "INCLUDE"), ("INCLUDE", "UK")]
    def make(side):
        return reports.Report({"backend": "mock"}, [
            dict(article_id=str(i), reference_decision="INCLUDE", reference_decision_raw="Included",
                 reference_source="Articles.ScreenedDecision", references_sha256="shared", evaluation_status="evaluated",
                 binary_decision=pair[side] if pair[side] != "UK" else "INCLUDE", screening_decision=pair[side])
            for i, pair in enumerate(pairs)
        ])
    left, right = make(0), make(1)
    assert reports.compare(left, right).counts == {
        "same_binary": 5, "different_binary": 2, "same_screening": 3, "different_screening": 4,
        "both_correct": 1, "both_incorrect": 1, "only_first_correct": 1, "only_second_correct": 1,
        "both_uk": 1, "only_first_uk": 1, "only_second_uk": 1, "not_evaluated": 0,
    }
    right.articles[-1]["reference_decision_raw"] = "Excluded"
    with pytest.raises(ValueError, match="incompatible human references"):
        reports.compare(left, right)
