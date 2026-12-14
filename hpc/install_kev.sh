#!/bin/bash
# One-time setup on a Compute Canada login node, which has internet access.
# Installs the Kev server and the Jev4SLR client, downloads the pinned Kev run and
# its base model into HF_HOME, and writes kev-<size>.env for the GPU job.
# Rerun with another KEV_SIZE to add a model size.

set -euo pipefail

KEV_SIZE=${KEV_SIZE:-4b}                 # 0.8b | 4b | 9b | 27b (27b needs an 80 GB H100)
KEV_REVISION=${KEV_REVISION:-main}       # Hub branch, tag, or commit. The env file records the full commit.
KEV_GIT_REF=${KEV_GIT_REF:-main}         # Kev server source. The env file records the full commit.
JEV_HOME=${JEV_HOME:-/project/def-syriani/$USER/Jev4SLR}
KEV_HOME=${KEV_HOME:-/project/def-syriani/$USER/kev}
HF_HOME=${HF_HOME:-${SCRATCH:-/scratch/$USER}/hf_home}
KEV_MODULES=${KEV_MODULES:-"StdEnv/2023 gcc python/3.12 arrow/17.0.0"}

KEV_SRC="$KEV_HOME/src"
KEV_VENV="$KEV_HOME/kev-venv"
JEV_VENV="$KEV_HOME/jev-venv"
ENV_FILE="$KEV_HOME/kev-$KEV_SIZE.env"

case "$KEV_SIZE" in
  0.8b | 4b | 9b | 27b) ;;
  *) echo "[ERROR] KEV_SIZE must be 0.8b, 4b, 9b, or 27b." >&2; exit 1 ;;
esac
if [ ! -f "$JEV_HOME/pyproject.toml" ]; then
  echo "[ERROR] Jev4SLR checkout not found at JEV_HOME=$JEV_HOME" >&2
  exit 1
fi

echo "=========================================="
echo "Kev installation"
echo "=========================================="
echo "Kev run:        jaredpalmer/kev-$KEV_SIZE@$KEV_REVISION"
echo "Kev source:     $KEV_GIT_REF -> $KEV_SRC"
echo "Jev4SLR:        $JEV_HOME"
echo "HF_HOME:        $HF_HOME"
echo "Env file:       $ENV_FILE"
echo "=========================================="

# shellcheck disable=SC2086
module load $KEV_MODULES
mkdir -p "$KEV_HOME" "$HF_HOME"
export HF_HOME HF_HUB_DISABLE_TELEMETRY=1

# Kev is not on PyPI. "pip install kev" installs an unrelated package.
if [ ! -d "$KEV_SRC/.git" ]; then
  git clone https://github.com/jaredpalmer/kev.git "$KEV_SRC"
fi
git -C "$KEV_SRC" fetch --tags origin
git -C "$KEV_SRC" checkout --detach "origin/$KEV_GIT_REF" 2>/dev/null || git -C "$KEV_SRC" checkout --detach "$KEV_GIT_REF"
KEV_SOURCE_COMMIT=$(git -C "$KEV_SRC" rev-parse HEAD)
echo "[INFO] Kev source commit: $KEV_SOURCE_COMMIT"

if [ ! -x "$KEV_VENV/bin/python" ]; then
  python -m venv "$KEV_VENV"
fi
"$KEV_VENV/bin/python" -m pip install --upgrade pip wheel
# Kev requires Python 3.12 or 3.13, torch>=2.6,<2.9, and transformers 5. pip prefers the
# Compute Canada wheelhouse build of torch when one satisfies the pin.
"$KEV_VENV/bin/python" -m pip install "${KEV_SRC}[serve]"

# Optional fused Qwen3.5 kernels. Kev only enables them with the exact flash-linear-attention version it pins.
FLA_VERSION=$(sed -n 's/^FLA_VERSION *= *"\([^"]*\)".*/\1/p' "$KEV_SRC/kev/fused_qwen35.py" 2>/dev/null || true)
if [ -n "$FLA_VERSION" ]; then
  "$KEV_VENV/bin/python" -m pip freeze | grep -iE '^(torch|transformers)==' >"$KEV_HOME/constraints.txt"
  if ! "$KEV_VENV/bin/python" -m pip install "flash-linear-attention==$FLA_VERSION" -c "$KEV_HOME/constraints.txt"; then
    echo "[WARNING] flash-linear-attention $FLA_VERSION did not install. Kev will serve without fused kernels."
  fi
else
  echo "[WARNING] Kev's FLA_VERSION pin was not found. Kev will serve without fused kernels."
fi

if [ ! -x "$JEV_VENV/bin/python" ]; then
  python -m venv "$JEV_VENV"
fi
"$JEV_VENV/bin/python" -m pip install --upgrade pip
"$JEV_VENV/bin/python" -m pip install -e "$JEV_HOME"

echo "[INFO] Downloading the Kev run and its base model..."
DOWNLOAD_RECORD="$KEV_HOME/.download-$KEV_SIZE"
"$KEV_VENV/bin/python" - "jaredpalmer/kev-$KEV_SIZE" "$KEV_REVISION" "$DOWNLOAD_RECORD" <<'PY'
import re
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from kev.checkpoint import read_meta

repo, revision, record = sys.argv[1:4]
# The patterns kev.checkpoint.resolve_run requests for a run.
run_dir = Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.pt", "*.txt", "*.jinja"]))
meta = read_meta(str(run_dir))
base_dir = Path(snapshot_download(meta.base, revision=meta.base_revision,
                                  ignore_patterns=["*.gguf", "*.onnx", "original/*"]))
for commit in (run_dir.name, base_dir.name):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        sys.exit(f"Unexpected Hugging Face snapshot directory: {commit}")
Path(record).write_text(f"{repo}@{run_dir.name}\n{meta.base}\n{meta.base_revision or base_dir.name}\n")
PY
{ read -r KEV_RUN; read -r KEV_BASE; read -r KEV_BASE_REVISION; } <"$DOWNLOAD_RECORD"
rm -f "$DOWNLOAD_RECORD"

echo "[INFO] Checking that the run and base load without network access..."
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$KEV_VENV/bin/python" - "$KEV_RUN" "$KEV_BASE" "$KEV_BASE_REVISION" <<'PY'
import sys

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

run, base, revision = sys.argv[1:4]
repo, _, commit = run.partition("@")
snapshot_download(repo, revision=commit, allow_patterns=["*.json", "*.safetensors", "*.pt", "*.txt", "*.jinja"])
AutoConfig.from_pretrained(base, revision=revision)
AutoTokenizer.from_pretrained(base, revision=revision)
PY

{
  printf '# Written by hpc/install_kev.sh on %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'export KEV_RUN=%q\n' "$KEV_RUN"
  printf 'export KEV_BASE=%q\n' "$KEV_BASE@$KEV_BASE_REVISION"
  printf 'export KEV_SOURCE_COMMIT=%q\n' "$KEV_SOURCE_COMMIT"
  printf 'export KEV_VENV=%q\n' "$KEV_VENV"
  printf 'export JEV_VENV=%q\n' "$JEV_VENV"
  printf 'export HF_HOME=%q\n' "$HF_HOME"
  printf 'export KEV_MODULES=%q\n' "$KEV_MODULES"
} >"$ENV_FILE"

echo "=========================================="
echo "[SUCCESS] Kev $KEV_SIZE is installed"
echo "=========================================="
echo "Pinned run:  $KEV_RUN"
echo "Base model:  $KEV_BASE@$KEV_BASE_REVISION"
echo "Env file:    $ENV_FILE"
echo "Use --model $KEV_RUN with --kev."
