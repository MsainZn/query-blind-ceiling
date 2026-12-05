#!/usr/bin/env bash
# E2: frozen encoders. "extract" = features only (GPU); "eval" = evaluation + summary; default = both.
# Usage: bash scripts/e2.sh [extract|eval|summary|all] [extra qbc args]
source "$(dirname "$0")/common.sh"
STAGE="${1:-all}"; shift || true
case "$STAGE" in
  extract) qbc e2-extract "$@" ;;
  eval)    qbc e2-eval "$@" ;;
  summary) qbc e2-summary "$@" ;;
  all)     rc=0; qbc e2-extract "$@" || rc=$?; qbc e2-eval "$@" || rc=$?; exit $rc ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
