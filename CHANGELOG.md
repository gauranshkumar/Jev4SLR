# Changelog

## Unreleased

- Added diagnostic sampling, versioned prompts and references, resumable concurrent SQLite experiments, and offline evaluation.
- Added in-process MockJev and four-way Choice with explicit uncertainty.
- Added the five-review aggregate benchmark bundle and a synthetic example that runs from a clean checkout.
- Added the `--kev` backend for self-hosted Kev with pinned runs and served-run verification, plus Compute Canada SLURM scripts. The schema now accepts the `kev` backend, so databases created before this change need a fresh snapshot.

## 0.1.0

- Added the single-article CLI for Jev Noul and binary Choice via OpenRouter.
- Added dry runs, response validation, threshold decisions, and per-attempt CSV and JSON evidence.
- Added offline automated tests for screening requests and responses.
