# Design decisions

## Decisions and evidence

Send the title and abstract as distinct state fields to the Decisions endpoint and pin the requested Jev version. Keep the request, raw response, native probabilities and confidence, and the execution record. Record the returned build and usage when available. Choice preserves the named distribution, including both MAYBE probabilities for four-way requests. New execution CSVs leave the binary decision field blank for four-way Choice. The existing internal SQLite projection remains part of the saved execution record. Effectiveness evaluation derives decisions from the native evidence. [OpenRouter Decisions guide](https://openrouter.ai/docs/guides/features/decisions)

MockJev is an HTTPX transport with deterministic response data generated from the request. For Choice with `K` options, it derives confidence from the returned probabilities using `(p_max - 1/K) / (1 - 1/K)`. The top-two gap agrees for binary Choice and can differ with more options. Saved MockJev responses keep their original values. The backend is frozen per experiment. Exports and evaluation reject combinations of MockJev and OpenRouter runs. [TypeSafe confidence calculation](https://docs.typesafe.ai/confidence#choice)

Kev, the open-weight reimplementation of Jev, serves TypeSafe's System One API. It accepts any model name and returns that name unchanged. A Kev experiment therefore names the Hugging Face run with its full commit (`jaredpalmer/kev-4b@<sha>`) and checks that `/v1/models` reports the same run before dispatch. Apart from the model, the Kev request matches the OpenRouter payload. Kev evidence uses the separate `kev` backend. Its response ID comes from `x-typesafe-request-id`, and its provider and cost stay blank. The schema change rejects databases created before it, under the no-migration policy. The execution log keeps the served dtype and calibration temperature because they can change native probabilities. [Kev](https://github.com/jaredpalmer/kev)

The E05-D2 BibTeX comparison uses identical instructions, title, abstract, and Choice definitions. The opt-in plan adds the available entry as `state.bibtex` after removing source export wrapping quotes. Missing-value markers leave the request identical to the baseline. The plan fingerprint includes the opt-in setting. The comparison measures the effect of offering the entry under the original screening instructions.

## Prompt adaptations

The [experimental protocol](experimental-protocol.md#prompt-adaptations) records the exact scope of each adaptation. Registered protocol JSON may also archive a primitive and ordered native outcome definitions.

## Sampling and resumption

The experiment fingerprint includes the configuration, prompt hash, and ordered request hashes. SQLite records each attempt and allows one accepted success per experiment and article. Status, resume, export, and evaluation select that success even if a later attempt failed. If there is no success, the latest attempt supplies status and retry information. Retries share the experiment ID and its attempt budget. An intentional repeat uses a new experiment ID with its own attempts and accepted evidence. An interrupted in-flight request can require another request if its response was never saved.

The [dataset provenance audit](trustse-provenance-audit.md) records the TRUSTSE population and the reason for complete-text eligibility.

### Reference snapshots and schema policy

New samples freeze the ordered article records and exact screening reference labels in the existing sample metadata transaction. The digest covers title, abstract, stored BibTeX, raw and mapped labels, dataset identity, eligibility, and the provenance envelope. The logical population digest identifies research data independently of physical SQLite bytes. New experiments created on a historical sample record a separate binding at plan registration. Existing experiment bindings and plan hashes keep their original meaning.

Historical reproduction requires the original frozen snapshot or a verified archive. An archive must supply the sample's exact reference rows and a saved fingerprint. The capture process verifies accepted request state and checks archived request, plan, and prediction hashes when the artifact contains them. The verified historical scope covers the sample. A legacy `evaluate` report identifies current research labels as unverified, while `reproduce` requires original evidence. `reevaluate` explicitly selects another snapshot, checks article identity and content, and exports separate results.

The existing SQLite schema supports the reference bindings. Its exact-shape check and no-migration policy still apply. Versioned protocol JSON is archived by digest next to the database. A registered prompt points to that archive, and the runner verifies it before constructing requests. Text-only registrations retain their existing payloads and fingerprints. Preserve the protocol archive alongside a database with configured protocols.

## Offline effectiveness evaluation

The [evaluation methodology](evaluation-methodology.md) defines the screening policies, confidence tolerance, and metrics.

### Historical comparative evidence

The [Increment 8A audit](experiments/8a-alignment.md) keeps the historical outcome-ID namespace, public curation keys, and revised SQLite IDs explicit. The researcher approved the 530 complete-text curation articles for aggregate comparison, supported by the dataset provenance and the identical totals of 109 INCLUDE and 421 EXCLUDE. Historical article-level equivalence remains unverified. The planned study separates frozen-policy results from retrospective confidence sweeps and discloses development overlap. Reciprocal unique bibliographic evidence may establish correspondence across versions. Approximate title matches and unresolved duplicates stay pending, and human references are excluded from matching.

The [curation source audit](trustse-provenance-audit.md#label-stages) establishes that `screened_decision` comes from the workbook's `SLR paper?` flag and that `final_decision` copies it. Evaluation describes agreement with the stored benchmark reference. This provenance finding preserves the exact stored labels and historical fingerprints.

Historical TP, TN, FP, FN, and UK are archived outcome categories. Only definite categories can establish the associated mapped reference and reported direction. Original native responses, score values, and gold labels without article-level evidence stay unavailable. The snapshot manifest binds the auditable evidence and confirmed mapping to logical fingerprints, with an explicit missing-original status when the raw dataset is unavailable. SQLite experiment records remain outside the dataset fingerprint. Existing metric definitions and protocol artifacts are used for the comparison.

### Development candidate selection

Increment 8B holds the D1 and D2 memberships, title and abstract, model build, and native outcome definitions fixed between the COT and SELECTION pairs. It changes the instructions alone in each same-primitive pair. E08 uses the researcher text directly, while E09 uses the existing four-way response instructions after the SELECTION criteria. Pooling uses the two disjoint samples and recomputes metrics from the combined article outcomes.

Assess prefiltering at equal false-negative budgets of zero through three on the pooled development data. Keep exact thresholds as retrospective evidence. A candidate that saves less work at each tested budget may still supply a distinct native distribution for offline scoring, when its split results and exclusion sets justify retaining it. [Increment 8B workflow](experiments/8b-selection.md)

### Frozen exclusion-only policies

`choice_exclusion_score_v1` applies an inclusive score gate only to a definite EXCLUDE from the zero-cutoff evaluator. Definite INCLUDE goes to human validation. Both native MAYBE outcomes go to full human screening. Execution failures and missing or invalid predictions receive separate statuses.

Use exact rational scores over the saved native probabilities. Treat positive affine score transforms as equivalent gate families. The 8C manifest freezes the selected binary and four-way policies, exact thresholds, reference and membership fingerprints, and decision rules. Threshold transfer uses both development directions and supplies exploratory evidence. The benchmark evaluates these policies as frozen, then reports retrospective tradeoffs separately. [8C procedure and artifacts](experiments/8c-exclusion-policy.md)

### Bounded concurrent execution

Use a bounded thread pool because the synchronous HTTPX client supports sharing connections across threads. Workers send and validate one prepared request and return the outcome. Only the coordinator accesses the experiment database and records progress. As of Increment 7D, it commits one registration group for the available slots before dispatch. When a worker completes, it writes the outcomes that are already available in one transaction. Workers can continue their independent exchanges during these short transactions. The separate process lock prevents a second executor from scheduling the same work. Exports read persisted sample ordinal. [HTTPX Client API](https://www.python-httpx.org/api/)

```mermaid
sequenceDiagram
    participant Runner as Coordinator
    participant DB as SQLite
    participant Pool as Worker pool
    participant HTTP as Shared HTTPX client
    participant Jev as Jev Decisions API
    Runner->>DB: Load frozen plan and accepted attempts
    Runner->>DB: Commit running attempts for free slots
    Runner->>Pool: Dispatch one request per article
    par First worker completes
        Pool->>HTTP: Send article A
        HTTP->>Jev: Submit one screening question for A
        Jev-->>HTTP: Return decision and usage for A
        HTTP-->>Pool: Return body and timing for A
        Pool-->>Runner: Return outcome for A
        Runner->>DB: Commit A and any other available outcomes
        Runner->>DB: Commit next eligible attempts for freed slots
        Runner->>Pool: Refill the freed slot
    and Another worker is still active
        Pool->>HTTP: Send article B
        HTTP->>Jev: Submit one screening question for B
        Jev-->>HTTP: Return decision and usage for B
        HTTP-->>Pool: Return body and timing for B
        Pool-->>Runner: Return outcome for B
        Runner->>DB: Commit outcome for B
    end
```

`--concurrency` controls the current session with a default of 1. Socket reuse preserves the request body and strips response cookies from subsequent requests. The coordinator releases the worker slot during an article’s backoff so another article can run. A 429 may delay the retry beyond the usual backoff via `Retry-After`. Retry delays are scheduled within the session. Ctrl+C stops admission and drains dispatched attempts subject to HTTPX’s configured phase timeouts. A hard interruption can leave a running row. Resume recovers it within the saved budget and skips accepted work. The unique accepted-success constraint prevents duplicate accepted predictions. It remains possible for a request to be billed again after its outcome was lost.

Execution settings are separate from inference fingerprints. The append-only execution log beside the database records a session ID, configured concurrency, inference fingerprint, and UTC dispatch and completion timestamps. SQLite retains request bodies, responses, and authoritative attempt status. A crash between a SQLite commit and a log write can leave telemetry incomplete. Sessions that resume at a different limit remain distinguishable. Historical records retain their existing evidence and fingerprints.

| Measurement | Boundaries |
| --- | --- |
| Session wall time | Runner entry through worker and client teardown and final status reads |
| Initialization and finalization | Runner entry to queue readiness, and scheduler exit to the final measurement |
| HTTP latency | From handing the request to HTTPX until its response body or transport error returns |
| Queueing time | From initial eligibility or a retry deadline to entering HTTPX |
| Article processing time | First dispatch in the session through committing the terminal outcome, including backoff and retries |
| Article end-to-end time | Initial queue readiness through committing the terminal outcome |
| Maximum and mean in flight | Overlap of measured HTTP intervals, and their summed duration divided by session wall time |
| Throughput | Accepted successes or measured requests in the session divided by session wall time |

Elapsed durations use monotonic clocks. The session log counts completed attempts, retries, 429s, transport timeouts, and HTTP timeout responses separately. Cache headers and provider usage are recorded when available. The report leaves session-wide HTTP overlap and request throughput unavailable if an attempt lacks HTTP timing. Article durations describe the current session even when an article had earlier attempts.

Increment 7D also records session-relative checkpoints for attempt eligibility, registration and commit, task submission and worker start, HTTP start and completion, worker finish, coordinator retrieval, and response persistence and commit. Queue occupancy and utilization use half-open monotonic intervals. The optional HTTP header-send trace separates time before headers from the HTTPX exchange. That interval includes connection setup and transport overhead. SQLite transaction totals separate lock acquisition, statements, and commits, and exclude time an outcome spends waiting for the coordinator. [HTTPCore trace extension](https://www.encode.io/httpcore/extensions/#trace)

At most one group of ready registrations or outcomes is written at a time. The group never exceeds the session concurrency, and the coordinator submits the registered jobs only after commit. Responses remain bounded by the same worker slots while storage catches up. A rollback leaves accepted attempts from prior commits intact and the affected running attempts recoverable. A cooperative stop during a commit drains the bounded work already admitted. SQLite keeps its existing journal, synchronization settings, foreign keys, and schema.

6C-PREP collects already-completed futures before registering another group. Progress reports outstanding futures separately from measured HTTP concurrency. The coordinator captures the UTC commit timestamp at the same commit boundary as the monotonic persistence timestamp. If a process stops between the registration commit and submission, each registered row remains recoverable and counts toward its article's existing attempt budget. Group registration means up to the configured concurrency can be in that state. The 7D performance measurements remain associated with the archived 7D runner.

## Experimental study references

### TRUSTSE limitations

See the [experimental protocol](experimental-protocol.md#trustse-limitations).

### Disjoint validation

See the [experimental protocol](experimental-protocol.md#disjoint-validation).

### Exclusion-oriented single-turn prefiltering

See the [experimental protocol](experimental-protocol.md#exclusion-oriented-single-turn-prefiltering).

### COT versus SELECTION

See the [experimental protocol](experimental-protocol.md#cot-versus-selection).

### Repeated inference measures

See the [experimental protocol](experimental-protocol.md#repeated-inference-measures).

### Concurrency study

See the [experimental protocol](experimental-protocol.md#concurrency-study).

## Cross-SLR aggregate alignment

The study uses the original 584 complete-text BEHAVE curation records, with 144 INCLUDE and 440 EXCLUDE references. The archive corroborates the size and definite confusion counts of both historical GPT-4-Turbo points. Observed historical metrics leave the UK class split and dependent measures unavailable. A separately labeled analysis shows what those metrics would be if the historical class totals matched curation. The existing TRUSTSE evidence enters the aggregate analysis without repeat inference. The runner validates the archived policies, ordered native definitions, reference snapshot, and exact request hashes before execution. [Increment 10 protocol](experiments/10-cross-slr.md)

The offline comparison counts automatic exclusions and false negatives at each review's historical operating points. It also checks whether rate-based dominance survives the full range of historical gold denominators consistent with the unknown UK split. Pooled confusion counts supply micro metrics, and review-level metrics supply macro summaries and quartiles. Metrics requiring unavailable historical class splits remain blank in both summaries. [Increment 10 analysis](experiments/10-cross-slr.md#phase-10c--offline-analysis)

## Historical BERNOULLI evidence

The archived GPT workbook uses confidence-weighted disagreement arbitration and its own reference coding. Its summary panel reports a classified fraction labeled WS. The historical BERNOULLI-GPT replay preserves those values and reference semantics. Prefiltering Work Saved uses the full-cohort automatic exclusion fraction.

The primary GPT–Jev comparison uses a shared post-policy consensus rule. Only matching definite decisions produce a definite combined decision. All other articles stay in human screening. Historical reference conflicts and unidentified UK labels remain unresolved at article level and enter the aggregate metrics through feasible sensitivity cases. Conditional-independence estimates retain fractional counts and are secondary to observed consensus. The observed-score Pareto analysis evaluates the two Jev gates retrospectively, with frozen policy performance reported separately. [Increment 11 methodology](experiments/11-bernoulli.md)

## Jev configuration names

Use Jev-Binary and Jev-FourWay in code, execution identifiers, documentation, and exports. Study and cohort suffixes distinguish individual executions. The rename updates label-dependent fingerprints. Request and response payloads, reference decisions, frozen gates, and screening metrics retain their original values.
