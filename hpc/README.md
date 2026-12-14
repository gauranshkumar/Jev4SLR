# Kev on Compute Canada

[Kev](https://github.com/jaredpalmer/kev) is an open-weight (Apache-2.0) reimplementation of Jev. It serves TypeSafe's System One API (`POST /v1/systemone`). With `--kev`, Jev4SLR sends the same Decisions payload it sends to OpenRouter to a Kev server that runs inside the GPU job. Only the pinned model name differs. The server binds to `127.0.0.1` on a free port and requires a fresh key for each job.

| File | Where | Purpose |
| --- | --- | --- |
| `install_kev.sh` | Login node, once per model size | Installs the Kev server and the Jev4SLR client, downloads the run and its base model, and writes `kev-<size>.env` |
| `kev_job.sh` | `sbatch` | Experiment list and SLURM settings. Starts Kev, runs the experiments, and stops Kev |
| `start_kev.sh` | Called by the job | Starts `kev.serve` offline and waits until `/v1/models` reports the pinned run |
| `run_kev_exp.sh` | Called by the job | Runs `python -m jev_screening run --kev` for each experiment and resumes accepted work |

## 1. Install on a login node

Login nodes have internet access. Compute nodes may not, so the job loads weights from `HF_HOME` with `HF_HUB_OFFLINE=1`.

~~~bash
cd /project/def-syriani/$USER
git clone https://github.com/esyriani/Jev4SLR.git
mkdir -p /scratch/$USER/logs          # SLURM does not create the --output directory
KEV_SIZE=4b bash Jev4SLR/hpc/install_kev.sh
~~~

The script loads `StdEnv/2023 gcc python/3.12 arrow/17.0.0`. Kev needs Python 3.12 or 3.13. It installs:

- Kev from source. `pip install kev` installs an unrelated package.
- Kev's pinned `flash-linear-attention` for fused kernels, when it installs cleanly.
- Jev4SLR into a separate small environment.

It downloads the run with the same file patterns that Kev uses, then downloads the base model and revision recorded in the run's `head.pt`. Before writing `kev-<size>.env`, it confirms that both resolve offline. The env file records `KEV_RUN=jaredpalmer/kev-<size>@<40-character commit>`. That string is the `--model` value, and the server must report the same run before any article is sent. Override the defaults with `KEV_REVISION`, `KEV_GIT_REF`, `KEV_HOME`, `HF_HOME`, or `KEV_MODULES`.

| Size | GPU | Suggested `--mem` | Notes |
| --- | --- | --- | --- |
| `0.8b` | Any (an H100 MIG slice is enough) | 16G | Smallest and least accurate |
| `4b` | `h100:1` or an H100 MIG slice | 32G | Recommended by Kev |
| `9b` | `h100:1` | 48G | Needs about 17 GB of GPU memory |
| `27b` | `h100:1` (80 GB) | 96G | 51 GB of bf16 weights. fp32 does not fit |

Kev runs on one GPU in one process. It has no tensor parallelism and batches up to 64 requests at a time. Do not request more than one GPU.

## 2. Prepare the database on a login node

Kev experiments use the `kev` backend value in `src/jev_screening/schema.sql`. This schema rejects existing results databases created before this change. Keep those databases with the earlier code. Copy a PromptSR snapshot without Jev tables, then register the sample and prompt using the [usual workflow](../docs/architecture.md#run-a-local-dataset-experiment). Use `--configuration` for the frozen four-way outcome definitions.

~~~bash
source /project/def-syriani/$USER/kev/kev-4b.env
module load $KEV_MODULES
cd /project/def-syriani/$USER/Jev4SLR
DB=/project/def-syriani/$USER/jev4slr-data/kev.sqlite
# Reuse the sampler arguments of the study being replicated so that the memberships match.
$JEV_VENV/bin/python -m scripts.sample_articles --input $DB --dataset TRUSTSE --stratify-by screening \
  --size <N> --seed <seed> --require-complete-text --sample-id trustse-cohort --output results/trustse-cohort.csv
$JEV_VENV/bin/python -m jev_screening register-prompt --database $DB --dataset TRUSTSE --prompt Jev-Binary \
  --original data/trustse-original.txt --protocol data/trustse-binary.txt
$JEV_VENV/bin/python -m jev_screening run --database $DB --name Jev-Binary-TRUSTSE-kev4b --dataset TRUSTSE \
  --prompt Jev-Binary --sample trustse-cohort --primitive choice --choice-options 2 --kev --model "$KEV_RUN" --dry-run
~~~

A dry run checks the plan offline and registers the experiment. Keep the database on `/project`. Files under `/scratch` are purged.

## 3. Submit

Edit the defaults at the top of `kev_job.sh`. `KEV_EXPERIMENTS` has one line per experiment: `NAME DATASET PROMPT SAMPLE PRIMITIVE CHOICE_OPTIONS`. Name each run after its frozen configuration, with a study and model suffix. Any setting can also be overridden at submission:

~~~bash
sbatch Jev4SLR/hpc/kev_job.sh
sbatch --export=ALL,KEV_SIZE=27b --mem=96G Jev4SLR/hpc/kev_job.sh
~~~

Ten minutes before the time limit, SLURM signals the job (`--signal=B:INT@600`). The executor stops admitting new requests, saves the in-flight responses, and exits with status 130. Resubmit the same job to continue. Accepted predictions are never requested again.

## 4. Monitor and inspect

~~~bash
squeue -u $USER
tail -f /scratch/$USER/logs/kev-<job_id>.out          # progress and experiment status
tail -f /scratch/$USER/logs/kev_server_<job_id>.log   # Kev server
$JEV_VENV/bin/python -m jev_screening status --database $DB --name Jev-Binary-TRUSTSE-kev4b
$JEV_VENV/bin/python -m jev_screening evaluate --database $DB --experiment Jev-Binary-TRUSTSE-kev4b --output results/kev-eval
~~~

Each attempt stores its request, raw Kev response, Kev request ID (`x-typesafe-request-id`), and token counts. Kev reports no cost. The `session_started` event in `<database>.jev-execution.jsonl` records the served model card: run, base, device, backend, dtype, temperature, and prefix cache. Reports refuse to combine Kev, OpenRouter, and MockJev experiments.

## Interactive check

~~~bash
salloc --account=def-syriani --gpus-per-node=h100:1 --cpus-per-task=8 --mem=32G --time=1:00:00
source /project/def-syriani/$USER/kev/kev-4b.env && module load $KEV_MODULES
export LOG_DIR=/scratch/$USER/logs KEV_PORT=8009
export KEV_API_KEY=$($JEV_VENV/bin/python -c 'import secrets; print(secrets.token_hex(24))')
bash /project/def-syriani/$USER/Jev4SLR/hpc/start_kev.sh
cd /project/def-syriani/$USER/Jev4SLR
KEV_BASE_URL=http://127.0.0.1:8009 $JEV_VENV/bin/python -m jev_screening screen --kev --model "$KEV_RUN" \
  --articles examples/articles.csv --article-id SYN-001 --protocol examples/screening-protocol.txt \
  --primitive choice --output results/kev-demo
kill "$(cat $LOG_DIR/kev_server_${SLURM_JOB_ID}.pid)"
~~~

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `KEV_SIZE` | `4b` | Selects `kev-<size>.env` |
| `JEV_DATABASE` | `/project/def-syriani/$USER/jev4slr-data/kev.sqlite` | Research snapshot with registered samples and prompts |
| `CONCURRENCY` | `16` | Simultaneous article requests (Kev batches up to 64) |
| `INCLUDE_BIBTEX` | `false` | Adds stored BibTeX as `state.bibtex` |
| `KEV_DTYPE` | Server default (bf16 on GPU) | `fp32` is the path Kev's evaluations use |
| `HOLD_NODE_ON_FAILURE` | `false` | Keeps the node and Kev alive after a failure until `touch /tmp/slurm_done_<job_id>` |
| `KEV_START_TIMEOUT` | `1800` | Seconds to wait for the model to load |

## Troubleshooting

- **`Kev serves …, not the requested …`**: The server loaded a different run. Use the `KEV_RUN` from the env file that matches `KEV_SIZE`.
- **Server exits during startup**: Check `kev_server_<job_id>.log`. An offline error such as `LocalEntryNotFoundError` means the weights are not in `HF_HOME`. Rerun `install_kev.sh`, and check that `/scratch` was not purged.
- **`does not have the current Jev schema`**: The database predates the `kev` backend. Start from a snapshot without Jev tables.
- **`changed configuration`**: An experiment name already exists with another model, backend, or prompt. Choose a new name.
- **Fused kernels off**: `flash-linear-attention` did not install. Kev still serves correctly, only more slowly.
