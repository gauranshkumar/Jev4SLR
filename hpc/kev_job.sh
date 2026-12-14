#!/bin/bash
#SBATCH --job-name=jev4slr-kev
#SBATCH --account=def-syriani
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --signal=B:INT@600
#SBATCH --output=/scratch/gauransh/logs/kev-%j.out
#SBATCH --error=/scratch/gauransh/logs/kev-%j.err
#SBATCH --mail-user=gauransh.kumar@umontreal.ca
#SBATCH --mail-type=ALL

# Serve the pinned Kev run on this GPU and screen the configured experiments against it.
# Run hpc/install_kev.sh on a login node first. Resubmitting the job resumes unfinished experiments.

set -u
set -o pipefail

# Edit the defaults, or override any of them at submission: sbatch --export=ALL,KEV_SIZE=27b hpc/kev_job.sh
export KEV_SIZE=${KEV_SIZE:-4b}
export KEV_HOME=${KEV_HOME:-/project/def-syriani/$USER/kev}
export JEV_HOME=${JEV_HOME:-/project/def-syriani/$USER/Jev4SLR}
export JEV_DATABASE=${JEV_DATABASE:-/project/def-syriani/$USER/jev4slr-data/kev.sqlite}
export LOG_DIR=${LOG_DIR:-/scratch/$USER/logs}
export CONCURRENCY=${CONCURRENCY:-16}
export INCLUDE_BIBTEX=${INCLUDE_BIBTEX:-false}
export HOLD_NODE_ON_FAILURE=${HOLD_NODE_ON_FAILURE:-false}
# Kev serves bf16 on GPUs by default. KEV_DTYPE=fp32 is Kev's evaluation path (not enough memory for 27b).
# export KEV_DTYPE=fp32

# One experiment per line: NAME DATASET PROMPT SAMPLE PRIMITIVE CHOICE_OPTIONS
# PROMPT and SAMPLE must already be registered in JEV_DATABASE.
export KEV_EXPERIMENTS=${KEV_EXPERIMENTS:-"
Jev-Binary-TRUSTSE-kev4b    TRUSTSE  Jev-Binary   trustse-cohort  choice  2
Jev-FourWay-TRUSTSE-kev4b   TRUSTSE  Jev-FourWay  trustse-cohort  choice  4
"}

ENV_FILE="$KEV_HOME/kev-$KEV_SIZE.env"
if [ ! -f "$ENV_FILE" ]; then
  echo "[ERROR] $ENV_FILE not found. Run KEV_SIZE=$KEV_SIZE hpc/install_kev.sh on a login node."
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Jev4SLR Kev job"
echo "=========================================="
echo "Job ID:         ${SLURM_JOB_ID:-N/A}"
echo "Node:           $(hostname)"
echo "Kev run:        $KEV_RUN"
echo "Database:       $JEV_DATABASE"
echo "Start time:     $(date)"
echo "=========================================="

# shellcheck disable=SC2086
module load $KEV_MODULES

# A fresh key per job keeps other users on a shared node away from this server. It is never printed.
KEV_API_KEY=$("$JEV_VENV/bin/python" -c 'import secrets; print(secrets.token_hex(24))')
KEV_PORT=$("$JEV_VENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
export KEV_API_KEY KEV_PORT

KEV_PID_FILE="$LOG_DIR/kev_server_${SLURM_JOB_ID:-local}.pid"
# shellcheck disable=SC2329  # invoked by the EXIT trap
stop_kev() {
  if [ -f "$KEV_PID_FILE" ]; then
    kill "$(cat "$KEV_PID_FILE")" 2>/dev/null || true
    rm -f "$KEV_PID_FILE"
  fi
}
trap stop_kev EXIT

# SLURM sends SIGINT 10 minutes before the time limit (--signal above). Background children of a
# script ignore SIGINT, so the runner receives SIGTERM and passes SIGINT to the Python executor.
CHILD=""
trap 'if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; fi' INT TERM

if ! SLURM_JOB_ID="${SLURM_JOB_ID:-local}" bash "$JEV_HOME/hpc/start_kev.sh"; then
  echo "[ERROR] Kev did not start."
  exit 1
fi

bash "$JEV_HOME/hpc/run_kev_exp.sh" &
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do
  wait "$CHILD" || true
done
wait "$CHILD"
EXPERIMENT_EXIT_CODE=$?
CHILD=""

echo "=========================================="
echo "Experiments finished"
echo "End time:  $(date)"
echo "Exit code: $EXPERIMENT_EXIT_CODE"
echo "=========================================="

if [ "$EXPERIMENT_EXIT_CODE" -eq 130 ]; then
  echo "[INFO] Stopped before the time limit. Resubmit with: sbatch $JEV_HOME/hpc/kev_job.sh"
elif [ "$EXPERIMENT_EXIT_CODE" -ne 0 ] && [ "$HOLD_NODE_ON_FAILURE" = "true" ]; then
  DONE_FILE="/tmp/slurm_done_${SLURM_JOB_ID}"
  echo "JOB FAILED — NODE AND KEV KEPT ALIVE"
  echo "SSH:     ssh $(hostname)"
  echo "Release: touch ${DONE_FILE}"
  echo "Cancel:  scancel ${SLURM_JOB_ID}"
  while [ ! -f "${DONE_FILE}" ]; do
    sleep 30
  done
  rm -f "${DONE_FILE}"
fi

exit "$EXPERIMENT_EXIT_CODE"
