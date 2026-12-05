#!/usr/bin/env bash
# E6: query-permutation test and patient-level bootstrap of the main comparisons, from saved per-query results
# (CPU only; nothing is trained or re-scored). Writes results/e6/{permutation,bootstrap}_<stamp>/.
# Usage: bash scripts/e6.sh [permutation|bootstrap|all] [extra qbc args, e.g. --datasets isic2019 --set n_boot=5000]
source "$(dirname "$0")/common.sh"
STAGE="${1:-all}"; shift || true
case "$STAGE" in
  permutation) qbc e6-permutation "$@" ;;
  bootstrap)   qbc e6-bootstrap "$@" ;;
  all)         qbc e6 "$@" ;;
  *) echo "unknown stage $STAGE (permutation|bootstrap|all)"; exit 2 ;;
esac
