#!/usr/bin/env bash
# scripts/run_inference.sh  — Sinegraf
set -Eeuo pipefail

# --- Paths ---
SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# --- Virtualenv (cross-platform bin paths) ---
VENV="$REPO_ROOT/.venv"
PYTHON="$VENV/bin/python"
PIP="$VENV/bin/pip"
case "$OSTYPE" in
  msys*|cygwin*|win32*) PYTHON="$VENV/Scripts/python.exe"; PIP="$VENV/Scripts/pip.exe" ;;
esac

# --- Create venv if missing ---
if [[ ! -d "$VENV" ]]; then
  python -m venv "$VENV"
fi

# --- Requirements (scripts/requirements.txt -> requirements.txt fallback) ---
REQ="$REPO_ROOT/scripts/requirements.txt"
if [[ ! -f "$REQ" && -f "$REPO_ROOT/requirements.txt" ]]; then
  REQ="$REPO_ROOT/requirements.txt"
fi

"$PIP" install --upgrade pip
if [[ -f "$REQ" ]]; then
  "$PIP" install -r "$REQ"
fi

# --- Inference arguments ---
CKPT="model/checkpoints/Sinegraf_step010841.pth"
TOK="model/tokenizer.json"
PROMPT="data/prompts/ornek.txt"
OUTDIR="outputs/runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTDIR"

# --- Sanity checks ---
[[ -f "$CKPT" ]]   || { echo "ERROR: Missing checkpoint: $CKPT"; exit 1; }
[[ -f "$TOK" ]]    || { echo "ERROR: Missing tokenizer:  $TOK"; exit 1; }
[[ -f "$PROMPT" ]] || { echo "ERROR: Missing prompt:     $PROMPT"; exit 1; }

# --- Run ---
"$PYTHON" scripts/run_inference.py \
  --checkpoint "$CKPT" \
  --tokenizer "$TOK" \
  --prompt_file "$PROMPT" \
  --max_new_tokens 64 \
  --temperature 1.0 \
  --top_k 32 \
  --top_p 0.9 \
  --override_num_heads 3 \
  --out_txt "$OUTDIR/out.txt"
