# Jev4SLR

Jev4SLR screens titles and abstracts for systematic literature reviews using TypeSafe Jev through OpenRouter. It supports Noul, binary Choice, and four-way Choice. MockJev exercises the same workflow offline. Human reference decisions stay local.

## Try it offline

Use Python 3.10 or later. In PowerShell, run from the repository root.

~~~powershell
py -3 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install -e '.[test]'
& $Python -m jev_screening validate-dataset --articles examples/articles.csv --references examples/references.csv --protocol examples/screening-protocol.txt
& $Python -m jev_screening screen --articles examples/articles.csv --article-id SYN-001 --protocol examples/screening-protocol.txt --primitive choice --choice-options 4 --mock --output results/demo
& $Python -m pytest -q
~~~

On macOS and Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the same commands. The example articles and labels are fictional. The mock writes its request, synthetic response, and result under `results/demo`. Use a fresh output path for another run.

## Use your own data

For a single article, pass `--title` and `--abstract`, or use a CSV with the same columns as the example. Add `--dry-run` to inspect the request. For live screening, set `OPENROUTER_API_KEY` in the process environment and run without `--mock`. The default versioned request model is `typesafe/jev-1.14`.

Dataset experiments use a local PromptSR-compatible SQLite file with `Dataset` and `Articles` tables. Use `--database` to select it. The sampler can stratify by historical outcomes, human screening decisions, or final decisions. Register the prompt and ordered sample before execution. The runner persists each attempt and resumes from accepted predictions. The evaluator reads stored predictions offline and keeps both MAYBE outcomes available for human screening.

To screen with the open-weight [Kev](https://github.com/jaredpalmer/kev) reimplementation of Jev, start a Kev server and pass `--kev --model jaredpalmer/kev-<size>@<commit>`. Set `KEV_BASE_URL` (default `http://127.0.0.1:8009`) and, if the server requires one, `KEV_API_KEY`. The request matches the OpenRouter payload except for the model, and the runner confirms that the server loaded the pinned run. [Compute Canada setup](hpc/README.md)

- [Architecture and example commands](docs/architecture.md)
- [Screening and evaluation definitions](docs/evaluation-methodology.md)
- [Experimental protocol and study history](docs/roadmap.md)

## Five-review benchmark

The public bundle covers 1,804 records from TRUSTSE, BEHAVE, ESM_2, TESTNN, and DTCPS. It includes the exact frozen Jev-Binary and Jev-FourWay prompts and gates, aggregate confusion counts, Work Saved and evidence-loss curves, and aggregate execution measurements. The historical GPT-4-Turbo comparison is unpaired. Historical metrics that require unavailable class totals are blank.

At the frozen operating points, Jev-Binary and Jev-FourWay saved 32.71% and 32.65% of screening work, respectively. Both missed 57 of 533 relevant records. Transfer varied by review. TESTNN had the highest frozen evidence loss, at 47.06% for Jev-Binary and 43.53% for Jev-FourWay.

[Benchmark data and results](benchmark/README.md) · [Frozen metrics](benchmark/frozen-results.csv) · [Retrospective curves](benchmark/retrospective-curves.svg)

Research runbooks under `docs/experiments/` describe the original offline replays. Their `data/` and `results/` paths refer to the private research workspace. The public bundle and the synthetic example can be inspected from a fresh checkout.
