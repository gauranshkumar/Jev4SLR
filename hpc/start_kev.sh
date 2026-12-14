#!/bin/bash
# Start a job-local Kev server on 127.0.0.1 and wait until it serves the pinned run.
# Requires the variables from kev-<size>.env plus KEV_API_KEY, KEV_PORT, and LOG_DIR.
# Writes the server PID to $LOG_DIR/kev_server_<job>.pid.

set -euo pipefail

: "${KEV_RUN:?Source kev-<size>.env first}" "${KEV_VENV:?}" "${HF_HOME:?}"
: "${KEV_API_KEY:?Set a job-local KEV_API_KEY}" "${KEV_PORT:?}" "${LOG_DIR:?}"
KEV_DEVICE=${KEV_DEVICE:-cuda}
KEV_START_TIMEOUT=${KEV_START_TIMEOUT:-1800}
JOB_ID=${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}

KEV_LOG="$LOG_DIR/kev_server_${JOB_ID}.log"
KEV_PID_FILE="$LOG_DIR/kev_server_${JOB_ID}.pid"

# Compute nodes may have no internet. Load only what install_kev.sh downloaded.
export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export KEV_RUN KEV_API_KEY KEV_PORT
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

echo "=========================================="
echo "Kev server"
echo "=========================================="
echo "Run:            $KEV_RUN"
echo "Base:           ${KEV_BASE:-unknown}"
echo "Kev source:     ${KEV_SOURCE_COMMIT:-unknown}"
echo "Device:         $KEV_DEVICE"
echo "Dtype:          ${KEV_DTYPE:-server default}"
echo "Endpoint:       http://127.0.0.1:$KEV_PORT"
echo "Log:            $KEV_LOG"
echo "=========================================="
nvidia-smi -L || true

mkdir -p "$LOG_DIR"
"$KEV_VENV/bin/python" -m kev.serve --run "$KEV_RUN" --host 127.0.0.1 --port "$KEV_PORT" --device "$KEV_DEVICE" \
  >"$KEV_LOG" 2>&1 &
KEV_PID=$!
echo "$KEV_PID" >"$KEV_PID_FILE"
echo "[INFO] Kev PID: $KEV_PID"

# Kev has no /health route. /v1/models answers once the model is loaded and reports the run it loaded.
check_run() {
  "$KEV_VENV/bin/python" - <<'PY'
import json
import os
import sys
import urllib.request

request = urllib.request.Request(f"http://127.0.0.1:{os.environ['KEV_PORT']}/v1/models",
                                 headers={"Authorization": "Bearer " + os.environ["KEV_API_KEY"]})
try:
    with urllib.request.urlopen(request, timeout=5) as response:
        runs = {card["run"] for card in json.load(response)["models"]}
except Exception:
    sys.exit(1)
if runs != {os.environ["KEV_RUN"]}:
    print(f"[ERROR] Kev loaded {sorted(runs)}, not {os.environ['KEV_RUN']}.")
    sys.exit(2)
PY
}

ELAPSED=0
while [ "$ELAPSED" -lt "$KEV_START_TIMEOUT" ]; do
  if ! kill -0 "$KEV_PID" 2>/dev/null; then
    echo "[ERROR] Kev server exited during startup."
    tail -50 "$KEV_LOG"
    exit 1
  fi
  STATUS=0
  check_run || STATUS=$?
  if [ "$STATUS" -eq 0 ]; then
    echo ""
    echo "[SUCCESS] Kev serves $KEV_RUN after ${ELAPSED}s"
    exit 0
  elif [ "$STATUS" -eq 2 ]; then
    kill "$KEV_PID" 2>/dev/null || true
    exit 1
  fi
  echo -n "."
  sleep 5
  ELAPSED=$((ELAPSED + 5))
done

echo ""
echo "[ERROR] Kev did not become ready within ${KEV_START_TIMEOUT}s"
tail -50 "$KEV_LOG"
kill "$KEV_PID" 2>/dev/null || true
exit 1
