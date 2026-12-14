#!/bin/bash
# Run each configured experiment against the job-local Kev server.
# A rerun resumes each experiment and skips accepted predictions.
# KEV_EXPERIMENTS holds one experiment per line: NAME DATASET PROMPT SAMPLE PRIMITIVE CHOICE_OPTIONS
# SIGTERM (or SIGINT) stops admission, lets in-flight requests finish, and saves them for resume.

set -euo pipefail

: "${JEV_VENV:?Source kev-<size>.env first}" "${KEV_RUN:?}" "${KEV_API_KEY:?}" "${KEV_PORT:?}"
: "${JEV_DATABASE:?}" "${KEV_EXPERIMENTS:?}"
CONCURRENCY=${CONCURRENCY:-16}
INCLUDE_BIBTEX=${INCLUDE_BIBTEX:-false}

export KEV_BASE_URL="http://127.0.0.1:$KEV_PORT" KEV_API_KEY
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

if [ ! -f "$JEV_DATABASE" ]; then
  echo "[ERROR] Database not found: $JEV_DATABASE"
  exit 1
fi

echo "=========================================="
echo "Jev4SLR experiments on Kev"
echo "=========================================="
echo "Database:       $JEV_DATABASE"
echo "Kev run:        $KEV_RUN"
echo "Endpoint:       $KEV_BASE_URL"
echo "Concurrency:    $CONCURRENCY"
echo "BibTeX state:   $INCLUDE_BIBTEX"
echo "Telemetry:      $JEV_DATABASE.jev-execution.jsonl"
echo "=========================================="

CHILD=""
STOP=false
# The executor installs its own SIGINT handler, which finishes in-flight requests before exiting with 130.
trap 'STOP=true; if [ -n "$CHILD" ]; then kill -INT "$CHILD" 2>/dev/null || true; fi' INT TERM

wait_for() {
  while kill -0 "$1" 2>/dev/null; do
    wait "$1" || true
  done
  wait "$1"
}

OVERALL=0
while read -r NAME DATASET PROMPT SAMPLE PRIMITIVE OPTIONS EXTRA <&3; do
  case "${NAME:-#}" in '#'*) continue ;; esac
  if [ "$STOP" = "true" ]; then
    OVERALL=130
    break
  fi
  if [ -z "${PRIMITIVE:-}" ] || [ -n "${EXTRA:-}" ]; then
    echo "[ERROR] Expected NAME DATASET PROMPT SAMPLE PRIMITIVE CHOICE_OPTIONS, got: $NAME $DATASET $PROMPT $SAMPLE ${PRIMITIVE:-} ${OPTIONS:-} ${EXTRA:-}"
    OVERALL=1
    continue
  fi
  ARGS=(run --database "$JEV_DATABASE" --name "$NAME" --dataset "$DATASET" --prompt "$PROMPT" --sample "$SAMPLE"
        --primitive "$PRIMITIVE" --kev --model "$KEV_RUN" --concurrency "$CONCURRENCY")
  if [ "$PRIMITIVE" = "choice" ]; then
    ARGS+=(--choice-options "${OPTIONS:-2}")
  fi
  if [ "$INCLUDE_BIBTEX" = "true" ]; then
    ARGS+=(--include-bibtex)
  fi

  echo "[INFO] $(date -u +%Y-%m-%dT%H:%M:%SZ) Starting $NAME"
  "$JEV_VENV/bin/python" -m jev_screening "${ARGS[@]}" </dev/null 2>&1 &
  CHILD=$!
  STATUS=0
  wait_for "$CHILD" || STATUS=$?
  CHILD=""

  if [ "$STOP" = "true" ] && [ "$STATUS" -eq 0 ]; then
    echo "[SUCCESS] $NAME is complete. Stopping before the next experiment."
    OVERALL=130
    break
  elif [ "$STATUS" -eq 0 ]; then
    echo "[SUCCESS] $NAME is complete."
  elif [ "$STATUS" -eq 130 ]; then
    echo "[INFO] $NAME was interrupted. Resubmit the job to resume."
    OVERALL=130
    break
  else
    echo "[ERROR] $NAME ended with failed or pending articles (exit $STATUS)."
    OVERALL=1
  fi
done 3<<<"$KEV_EXPERIMENTS"

exit "$OVERALL"
