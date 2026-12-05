#!/usr/bin/env bash
# E7: checks requested in review, from the prepared data, the training labels and the cached E2 features
# (nothing is trained). Writes <work>/results/e7/review_<stamp>/. Copy that folder to results/e7/ in the code folder.
# Usage: bash scripts/e7.sh [all|labels|random_exact|perm_oracle|label_aware|resplit] [extra qbc args, e.g. --datasets isic2019]
#   random_exact needs only the prepared labels (CPU, a few minutes): exact expected scores of a random ranking.
source "$(dirname "$0")/common.sh"
STAGE="${1:-all}"; shift || true
case "$STAGE" in
  all) qbc e7 "$@" ;;
  labels|random_exact|perm_oracle|label_aware|resplit) qbc e7 --set "stages=[$STAGE]" "$@" ;;
  *) echo "unknown stage $STAGE (all|labels|random_exact|perm_oracle|label_aware|resplit)"; exit 2 ;;
esac
