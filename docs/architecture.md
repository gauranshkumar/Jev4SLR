# Architecture

- **Research data** reads the PromptSR SQLite snapshot and shares dataset lookup and human-label mapping across the sampler and reference exporter. Article CSVs and reference CSVs have separate schemas.
- **Screening** builds Decisions payloads from the title, abstract, and protocol. It validates native Noul and Choice answers and derives the binary threshold decision.
- **Execution** selects OpenRouter, a self-hosted Kev server, or MockJev and passes all three through the same HTTP response parser. Before a Kev session, it checks that `/v1/models` reports the pinned run and logs that model card. One outcome representation supplies response metadata, prediction fields, and error status to both output paths.
- **Storage** writes exclusive CSV and JSON bundles. A failed multi-file write removes the files created by that write.
- **Experiments** use the five tables in [schema.sql](../src/jev_screening/schema.sql). One coordinator owns the SQLite writes. It commits attempts for available slots before submitting them to the worker pool, and commits outcomes already available when the pool returns. The runner checks the plan fingerprint on resume. Status and export use the accepted success for each article, with the latest attempt as a status fallback.
- **Evaluation** reads a consistent SQLite snapshot and reuses experiment and reference lookups. Pure policy and metric functions evaluate Noul, binary Choice, and four-way Choice. CSV reports preserve native evidence, abstention reasons, and the exact human labels and their fingerprint.

The SQLite research tables and the Jev schema coexist. The schema is applied only when the database has no Jev objects. Experiment planning builds requests from article text and the registered prompt. It records reference provenance separately, for local reporting.

Versioned reference snapshots live in the existing sample metadata and bind experiments to the original labels and article content. Offline reevaluation checks identity and content compatibility before joining another snapshot. Structured screening protocols use content-addressed JSON archives adjacent to SQLite. The `study_provenance`, `repeated_inference`, `concurrency_study`, `screening_analysis`, `operating_points`, and `repetition_reports` modules provide reusable study procedures. Dataset scripts retain their study configurations and report layouts.

The configured concurrency bounds the combined number of submitted, executing, and completed but uncommitted attempts. Workers perform the HTTP exchange and validate the response. The coordinator takes the first available completion and collects other finished futures without waiting for them. A failed write rolls back its transaction. Resume skips accepted records and recovers durable running attempts within their individual budgets. The execution log measures worker scheduling, HTTP overlap, coordinator waiting, and SQLite operation and commit times separately.

## Run a local dataset experiment

Use an existing PromptSR-compatible SQLite snapshot. In these examples, replace `REVIEW` with the dataset name and supply the two prompt files. The sampler initializes Jev tables and stores the ordered sample. Use fresh identifiers and output paths when repeating the example.

~~~powershell
python -m scripts.sample_articles --input data/local.sqlite --dataset REVIEW --stratify-by screening --size 20 --seed 42 --require-complete-text --sample-id demo-sample --output results/demo-sample.csv
python -m jev_screening register-prompt --database data/local.sqlite --dataset REVIEW --prompt COT --original data/review-original.txt --protocol data/review-adapted.txt
python -m jev_screening run --database data/local.sqlite --name demo-experiment --dataset REVIEW --prompt COT --sample demo-sample --primitive choice --choice-options 4 --mock
python -m jev_screening evaluate --database data/local.sqlite --experiment demo-experiment --output results/demo-evaluation
~~~

Use `status` and `resume` with the same experiment name and database if execution stops. Study scripts that generate figures use the optional `analysis` installation extra. [Public benchmark](../benchmark/README.md)
