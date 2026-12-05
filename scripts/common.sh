#!/usr/bin/env bash
# Sourced by every script: strict mode, work dir, caches, a new timestamped log per invocation.
set -euo pipefail
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Settings: local.env in the code folder (copy local.env.example), so nothing has to be typed in the terminal.
# A variable already exported in the terminal wins over the file. Windows line endings and a Notepad BOM are fine.
load_env_file() {
  local f="$1" line key val n=0
  [[ -f "$f" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line%$'\r'}"; line="${line#$'\xEF\xBB\xBF'}"
    [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
    line="${line#"${line%%[![:space:]]*}"}"; line="${line#export }"
    if [[ "$line" != *=* ]]; then echo "local.env line $n ignored (no '='): $line" >&2; continue; fi
    key="${line%%=*}"; val="${line#*=}"
    key="${key//[[:space:]]/}"
    val="${val#"${val%%[![:space:]]*}"}"; val="${val%"${val##*[![:space:]]}"}"
    if [[ ${#val} -ge 2 && ( ( "$val" == \"*\" ) || ( "$val" == \'*\' ) ) ]]; then val="${val:1:${#val}-2}"; fi
    if [[ ! "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then echo "local.env line $n ignored (bad name '$key')" >&2; continue; fi
    [[ -n "${!key+x}" ]] || export "$key=$val"
  done < "$f"
}
load_env_file "$CODE_DIR/local.env"
# kaggle.json next to the code is used when no KAGGLE_USERNAME/KAGGLE_KEY are set
if [[ -z "${KAGGLE_CONFIG_DIR:-}" && -f "$CODE_DIR/kaggle.json" ]]; then export KAGGLE_CONFIG_DIR="$CODE_DIR"; fi

if [[ -z "${QBC_WORK:-}" ]]; then
  # No silent default: a forgotten export once sent a run to a second, empty work folder.
  echo "QBC_WORK is not set. Put it in $CODE_DIR/local.env (copy local.env.example), e.g.  QBC_WORK=/c/Users/you/qbc_work" >&2
  echo "(QBC_WORK=$CODE_DIR/work uses the folder inside the code, as before.)" >&2
  exit 2
fi
export QBC_WORK
export PYTHONUTF8="${PYTHONUTF8:-1}"   # Windows: a cp1252 console otherwise crashes on progress bars
export HF_HOME="${HF_HOME:-$QBC_WORK/weights/hf}"
export TORCH_HOME="${TORCH_HOME:-$QBC_WORK/weights/torch}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
# Reproducibility: fixed Python hashing, deterministic cuBLAS/cuDNN kernels (QBC_DETERMINISTIC=0 to trade it for speed)
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export QBC_DETERMINISTIC="${QBC_DETERMINISTIC:-1}"
mkdir -p "$QBC_WORK/logs"
cd "$CODE_DIR"
SCRIPT_NAME="$(basename "${BASH_SOURCE[1]:-$0}" .sh)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$$"
LOG_FILE="$QBC_WORK/logs/${SCRIPT_NAME}_${STAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "== ${SCRIPT_NAME} $* | $(date -u) | work: $QBC_WORK | log: $LOG_FILE"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
UV_RUN=(uv run)
if [[ -f "$CODE_DIR/uv.lock" && "${QBC_UNLOCKED:-0}" != "1" ]]; then
  UV_RUN=(uv run --frozen)
fi
qbc() { "${UV_RUN[@]}" python -m qbc "$@"; }
