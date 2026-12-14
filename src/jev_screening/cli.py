"""Command-line screening, dataset, and experiment workflows."""

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

from . import client, datasets, evaluation_reports, experiment_db, experiments, reference_snapshots, research, screening, storage
from .execution import ScreeningSession


def _nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must contain text")
    return value


def _concurrency(value: str) -> int:
    try:
        return experiments.validate_concurrency(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Concurrency must be a positive integer.") from exc


def _threshold(value: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from None
    if not number.is_finite() or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1")
    return number


def _timeout(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a finite positive number of seconds") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number of seconds")
    return number


def _model(value: str) -> str:
    if not (client.VERSIONED_MODEL.fullmatch(value) or client.KEV_MODEL.fullmatch(value)):
        raise argparse.ArgumentTypeError("use a versioned Jev ID such as typesafe/jev-1.14 or, with --kev, "
                                         "a pinned Kev run such as jaredpalmer/kev-4b@<40-character commit>")
    return value


def _backend(args: argparse.Namespace) -> str:
    return "mock" if args.mock else "kev" if args.kev else "openrouter"


def _resolve_model(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    backend = _backend(args)
    if args.model is None:
        if backend == "kev":
            parser.error("--kev requires --model with the pinned run the server loaded")
        args.model = client.DEFAULT_MODEL
    if not experiments.model_pattern(backend).fullmatch(args.model):
        parser.error("--kev requires a pinned Kev run" if backend == "kev" else "Kev runs require --kev")


def _choice_options(args: argparse.Namespace) -> int:
    if args.choice_options is not None:
        return args.choice_options
    return 4 if args.mock and args.primitive == "choice" else 2


def _validate_dataset(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        articles, articles_sha256 = datasets.load_articles(args.articles)
        references, references_sha256 = datasets.load_references(args.references)
        _, protocol_sha256 = datasets.load_protocol(args.protocol)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    missing_references = len(articles.keys() - references.keys())
    missing_articles = len(references.keys() - articles.keys())
    if missing_references or missing_articles:
        parser.error(f"article IDs differ: {missing_references} without a reference decision and "
                     f"{missing_articles} references without an article")

    counts = Counter(references.values())
    missing_abstracts = sum(not article.abstract.strip() for article in articles.values())
    print(f"Validated {len(articles)} articles and reference decisions.")
    print(f"Reference decisions: INCLUDE {counts[screening.INCLUDE]}, EXCLUDE {counts[screening.EXCLUDE]}")
    print(f"Articles missing an abstract: {missing_abstracts}")
    print(f"Articles SHA-256 ({args.articles.name}): {articles_sha256}")
    print(f"References SHA-256 ({args.references.name}): {references_sha256}")
    print(f"Protocol SHA-256 ({args.protocol.name}): {protocol_sha256}")
    return 0


def _load_article(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[datasets.Article, dict]:
    if args.articles is None:
        if args.abstract is None:
            parser.error("--abstract is required with --title")
        return datasets.Article(args.title, args.abstract), {}
    if args.abstract is not None:
        parser.error("--abstract is only used with --title")
    try:
        articles, fingerprint = datasets.load_articles(args.articles)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    article = articles.get(args.article_id)
    if article is None:
        parser.error(f"article ID {args.article_id!r} was not found in {args.articles}")
    if not article.abstract.strip():
        parser.error(f"article ID {args.article_id!r} is missing an abstract")
    return article, {"articles_file": args.articles.name, "articles_sha256": fingerprint}


def _screen(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.dry_run and args.output is None:
        parser.error("--output is required for an API attempt")
    choice_options = _choice_options(args)
    if choice_options == 4 and args.primitive != "choice":
        parser.error("four options are only supported for Choice")
    try:
        session = ScreeningSession(backend=_backend(args))
        session.check_inputs((args.article_id, args.title or "", args.abstract or "", str(args.articles),
                              str(args.protocol), str(args.output)))
    except ValueError as exc:
        parser.error(str(exc))

    article, article_provenance = _load_article(args, parser)
    try:
        instructions, fingerprint = datasets.load_protocol(args.protocol)
    except (OSError, UnicodeError) as exc:
        parser.error(f"could not read the UTF-8 protocol file ({exc})")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        session.check_inputs((article.title, article.abstract, instructions))
    except ValueError as exc:
        parser.error(str(exc))

    payload = screening.build_request(title=article.title, abstract=article.abstract,
                                      instructions=instructions, primitive=args.primitive,
                                      model=args.model, choice_options=choice_options)
    request_json = screening.encode_request(payload)
    if args.dry_run:
        print(request_json.decode("ascii"), end="")
        return 0
    if args.kev:
        try:
            session.verify_server(args.model, args.timeout)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    try:
        storage.write_request(args.output, request_json)
    except FileExistsError:
        print(f"Error: output already exists at {args.output}. Choose a new directory.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: could not save the request ({exc}).", file=sys.stderr)
        return 1

    row = {
        "run_id": str(uuid4()),
        "article_id": args.article_id,
        "timestamp_utc": experiment_db.utc_now(),
        "model_requested": args.model,
        "primitive": args.primitive,
        "backend": _backend(args),
        "threshold": args.threshold,
        "protocol_file": args.protocol.name,
        "protocol_sha256": fingerprint,
        "request_timeout_seconds": args.timeout,
        **article_provenance,
    }
    outcome = session.submit(request_json, model=args.model, primitive=args.primitive, threshold=args.threshold,
                             timeout=args.timeout, choice_options=choice_options)
    row.update(outcome.record())
    if choice_options == 4:
        row["decision"] = None

    try:
        storage.write_result(args.output, outcome.exchange.response_json, row)
    except OSError as exc:
        print(f"Error: could not save the result ({exc}).", file=sys.stderr)
        return 1

    if outcome.error:
        print(f"Error: {outcome.error} Artifacts saved to {args.output}.", file=sys.stderr)
        return 1
    prediction = outcome.prediction
    label = "[MockJev] " if args.mock else "[Kev] " if args.kev else ""
    if choice_options == 4:
        print(f"{label}{args.article_id}: Native Choice {prediction.native_choice} (confidence={prediction.native_confidence})")
    else:
        print(f"{label}{args.article_id}: {prediction.decision} "
              f"(P(INCLUDE)={prediction.probability_include}, "
              f"P(EXCLUDE)={prediction.probability_exclude}, threshold={args.threshold})")
    if choice_options == 2 and prediction.native_choice is not None:
        print(f"Native Choice: {prediction.native_choice} (confidence={prediction.native_confidence})")
    print(f"Artifacts saved to {args.output}.")
    return 0


def _add_screening_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--primitive", required=True, choices=screening.PRIMITIVES)
    parser.add_argument("--model", type=_model,
                        help=f"versioned OpenRouter Jev model (default: {client.DEFAULT_MODEL}); "
                             "with --kev, the pinned run the server loaded")
    parser.add_argument("--threshold", default=screening.DEFAULT_THRESHOLD, type=_threshold,
                        help="minimum inclusion probability (default: %(default)s)")
    parser.add_argument("--timeout", default=client.DEFAULT_TIMEOUT, type=_timeout,
                        help="HTTP timeout in seconds (default: %(default)s)")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--mock", action="store_true", help="use the local MockJev transport without an API key")
    backends.add_argument("--kev", action="store_true",
                          help=f"use a self-hosted Kev server at {client.KEV_URL_VARIABLE} "
                               f"(default: {client.DEFAULT_KEV_URL}) with optional {client.KEV_KEY_VARIABLE}")
    parser.add_argument("--choice-options", type=int, choices=(2, 4),
                        help="number of Choice options (default: 4 for MockJev, 2 otherwise)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m jev_screening")
    commands = parser.add_subparsers(dest="command", required=True)
    screen = commands.add_parser("screen", help="screen one article by title and abstract")
    screen.add_argument("--article-id", required=True, type=_nonblank)
    article_source = screen.add_mutually_exclusive_group(required=True)
    article_source.add_argument("--title", type=_nonblank, help="title supplied on the command line")
    article_source.add_argument("--articles", type=Path, help="article CSV to look up by ID")
    screen.add_argument("--abstract", type=_nonblank, help="abstract supplied with --title")
    screen.add_argument("--protocol", required=True, type=Path, help="UTF-8 screening instructions")
    _add_screening_options(screen)
    screen.add_argument("--output", type=Path, help="new directory for this API attempt")
    screen.add_argument("--dry-run", action="store_true", help="print the request JSON without sending it")

    validate = commands.add_parser("validate-dataset", help="check articles, reference decisions, and protocol locally")
    validate.add_argument("--articles", required=True, type=Path)
    validate.add_argument("--references", required=True, type=Path)
    validate.add_argument("--protocol", required=True, type=Path)

    run = commands.add_parser("run", help="create or run an experiment with an explicit sample")
    resume = commands.add_parser("resume", help="resume an experiment using its saved configuration")
    status = commands.add_parser("status", help="inspect experiment progress and recorded usage")
    export = commands.add_parser("export", help="export experiments with local human reference labels")
    sample = commands.add_parser("sample-status", help="inspect a persisted sample and its composition")
    prompt = commands.add_parser("register-prompt", help="register original and adapted prompt snapshots")
    evaluate = commands.add_parser("evaluate", help="evaluate stored predictions against human screening labels")
    reproduce = commands.add_parser("reproduce", help="evaluate against an experiment's original verified references")
    reevaluate = commands.add_parser("reevaluate", help="evaluate existing predictions against another reference snapshot")
    capture = commands.add_parser("capture-reference", help="archive a dataset snapshot or verify historical references")
    compare = commands.add_parser("compare", help="compare two evaluations on matching article IDs")
    for command in (run, resume, status, export, sample, prompt, evaluate, compare, capture, reproduce, reevaluate):
        command.add_argument("--database", type=Path, default=experiment_db.DEFAULT_DATABASE,
                             help="existing research SQLite file (default: %(default)s)")

    for command in (evaluate, reproduce, reevaluate):
        command.add_argument("--experiment", required=True, action="append", type=_nonblank,
                             help="repeat to select multiple experiments")
    reproduce.add_argument("--reference-snapshot", type=Path, help="verified historical snapshot")
    reevaluate.add_argument("--reference-snapshot", type=Path, required=True)
    capture_scope = capture.add_mutually_exclusive_group(required=True)
    capture_scope.add_argument("--dataset", type=_nonblank)
    capture_scope.add_argument("--experiment", type=_nonblank)
    capture.add_argument("--basis", choices=("screening", "final"), default="screening")
    capture.add_argument("--stage", type=_nonblank, default="unverified")
    capture.add_argument("--dataset-version", type=_nonblank)
    capture.add_argument("--artifact", type=Path, help="an archived article-level evaluation CSV")
    capture.add_argument("--references-sha256", type=_nonblank, help="the independently archived reference fingerprint")
    capture.add_argument("--output", type=Path, required=True)
    compare.add_argument("--experiments", required=True, nargs=2, type=_nonblank, metavar=("FIRST", "SECOND"))
    comparisons = compare.add_mutually_exclusive_group()
    comparisons.add_argument("--prompt-comparison", action="store_true",
                             help="verify that the registered screening instructions are the only request difference")
    comparisons.add_argument("--decision-formulation-comparison", action="store_true",
                             help="verify the exact TRUSTSE exclusion wording, including native outcome descriptions")
    for command in (evaluate, compare, reproduce, reevaluate):
        command.add_argument("--confidence-threshold", type=_threshold,
                             help="minimum derived confidence (default: native categorical for four-way Choice, zero otherwise)")
        command.add_argument("--allow-partial", action="store_true", help="report incomplete experiments as partial")
        command.add_argument("--output", type=Path, required=command is reevaluate, help="new directory for evaluation CSVs")
        command.add_argument("--include-text", action="store_true", help="include titles and abstracts in articles.csv")

    for command in (run, resume, status):
        command.add_argument("--name", required=True, type=_nonblank)
    for command in (run, resume):
        command.add_argument("--dry-run", action="store_true", help="validate planned requests offline")
        command.add_argument("--concurrency", type=_concurrency, default=experiments.DEFAULT_CONCURRENCY,
                             help="maximum simultaneous article requests (default: %(default)s)")
    for command in (run, resume, export):
        command.add_argument("--include-bibtex", action="store_true",
                             help="use available article BibTeX as additional state")
    for command in (run, prompt):
        command.add_argument("--dataset", required=True, type=_nonblank)
        command.add_argument("--prompt", required=True, type=_nonblank)
    for command in (run, sample):
        command.add_argument("--sample", required=True, type=_nonblank)
    _add_screening_options(run)
    run.add_argument("--max-attempts", type=int, default=experiments.DEFAULT_MAX_ATTEMPTS,
                     help="total attempts per article, including retries (default: %(default)s)")
    prompt.add_argument("--original", required=True, type=Path)
    prompt.add_argument("--protocol", required=True, type=Path, help="adapted UTF-8 prompt file")
    prompt.add_argument("--configuration", type=Path, help="versioned protocol JSON with ordered native outcomes")
    export.add_argument("--name", action="append", required=True, type=_nonblank, help="repeat for multiple runs")
    export.add_argument("--output", required=True, type=Path, help="new CSV file")

    args = parser.parse_args(argv)
    if args.command in ("screen", "run"):
        _resolve_model(args, screen if args.command == "screen" else run)
    if args.command == "validate-dataset":
        return _validate_dataset(args, validate)
    if args.command == "screen":
        return _screen(args, screen)
    if args.command == "capture-reference":
        if args.experiment is not None:
            if args.artifact is None or args.references_sha256 is None:
                capture.error("historical capture requires --artifact and --references-sha256")
            if args.basis != "screening" or args.dataset_version is not None or args.stage != "unverified":
                capture.error("historical capture preserves the archived screening column and its known provenance")
        elif args.artifact is not None or args.references_sha256 is not None:
            capture.error("--artifact and --references-sha256 are only for historical experiments")
        try:
            connection = experiment_db.open_database if args.experiment else research.connect
            with connection(args.database, writable=False) as db:
                db.execute("BEGIN")
                snapshot = (evaluation_reports.capture_verified_reference(db, args.experiment, args.artifact,
                                                                         args.references_sha256)
                            if args.experiment else reference_snapshots.capture_dataset(
                                db, args.dataset, args.basis, args.stage, args.database, args.dataset_version))
            reference_snapshots.save(snapshot, args.output)
            print(f"Saved reference snapshot {snapshot.sha256} to {args.output}.")
        except (OSError, ValueError, sqlite3.Error, csv.Error) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command in ("evaluate", "compare", "reproduce", "reevaluate"):
        paired = args.command == "compare"
        try:
            snapshot_path = getattr(args, "reference_snapshot", None)
            evaluation_reports.report(args.database, args.experiments if paired else args.experiment,
                                      args.confidence_threshold, paired=paired, allow_partial=args.allow_partial,
                                      include_text=args.include_text, output=args.output,
                                      prompt_comparison=paired and args.prompt_comparison,
                                      decision_formulation=paired and args.decision_formulation_comparison,
                                      reference_snapshot=reference_snapshots.load(snapshot_path) if snapshot_path else None,
                                      reference_mode=args.command if args.command in ("reproduce", "reevaluate") else "auto")
        except (OSError, ValueError, InvalidOperation, sqlite3.Error, csv.Error) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0
    return _experiment_command(args)


def _experiment_command(args: argparse.Namespace) -> int:
    try:
        with experiment_db.open_database(args.database) as db:
            if args.command == "register-prompt":
                fingerprint = experiment_db.register_prompt(db, args.dataset, args.prompt, args.original, args.protocol,
                                                            configuration=args.configuration)
                print(f"Registered {args.dataset}/{args.prompt}. Adapted SHA-256: {fingerprint}")
            elif args.command == "sample-status":
                sample = experiment_db.sample_record(db, args.sample)
                counts = experiment_db.sample_composition(db, args.sample)
                print(f"Sample {args.sample} in {sample['dataset']}: {sum(counts.values())} articles.")
                print(f"Screening labels: INCLUDE {counts['INCLUDE']}, EXCLUDE {counts['EXCLUDE']}")
                if counts["unavailable"]:
                    print(f"Unavailable screening labels: {counts['unavailable']}")
                metadata = json.loads(sample["metadata_json"])
                snapshot = metadata.pop("reference_snapshot", None)
                if snapshot:
                    metadata["reference_snapshot_sha256"] = snapshot["snapshot_sha256"]
                attached = metadata.pop("new_experiment_references", {})
                if attached:
                    metadata["new_experiment_reference_sha256"] = {
                        name: document["snapshot_sha256"] for name, document in attached.items()}
                print(json.dumps(metadata))
            elif args.command == "export":
                count = experiments.export_results(db, args.name, args.output, include_bibtex=args.include_bibtex)
                print(f"Exported {count} rows to {args.output}.")
            else:
                config = (experiments.Config(args.name, args.dataset, args.sample, args.prompt, args.model,
                                             args.primitive, args.threshold, args.timeout, args.max_attempts,
                                             backend=_backend(args),
                                             choice_options=_choice_options(args))
                          if args.command == "run" else experiments.load_config(db, args.name))
                if args.command == "status":
                    experiments.print_status(db, config)
                    experiments.print_usage(db, config.name)
                else:
                    if not args.dry_run:
                        return experiments.execute(db, args.database, config, include_bibtex=args.include_bibtex,
                                                   concurrency=args.concurrency)
                    experiments.dry_run(db, experiments.prepare(db, config, include_bibtex=args.include_bibtex),
                                        concurrency=args.concurrency)
    except KeyboardInterrupt:
        print("Execution interrupted. Use resume to continue the saved experiment.", file=sys.stderr)
        return 130
    except (OSError, ValueError, InvalidOperation, sqlite3.Error, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
