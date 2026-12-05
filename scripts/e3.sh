#!/usr/bin/env bash
# E3: sampler experiments. Default: fine-tuning (configs/e3.yaml), then the Theorem 3 checks.
# Usage: bash scripts/e3.sh [finetune|head|head-pair|finetune-pair|analyze] [extra qbc args]
#   head-pair / finetune-pair: the same runs with anchors drawn proportional to degree (anchor_law: pair);
#   finetune-pair runs on the multi-label sets only (CBIS-DDSM, RFMiD), which are small.
source "$(dirname "$0")/common.sh"
MODE="${1:-finetune}"; shift || true
# If some runs fail, the rest still train and the analysis still runs on what finished; the exit code says so.
rc=0
case "$MODE" in
  finetune) qbc e3 --config e3.yaml "$@" || rc=$?; qbc e3-analyze --config e3.yaml --set mode=finetune || rc=$? ;;
  head)     qbc e3 --config e3_head.yaml "$@" || rc=$?; qbc e3-analyze --config e3_head.yaml --set mode=head || rc=$? ;;
  head-pair) qbc e3 --config e3_head.yaml --set anchor_law=pair "$@" || rc=$?
             qbc e3-analyze --config e3_head.yaml --set mode=head || rc=$? ;;
  finetune-pair) qbc e3 --config e3.yaml --set anchor_law=pair --datasets cbis_ddsm rfmid "$@" || rc=$?
                 qbc e3-analyze --config e3.yaml --set mode=finetune || rc=$? ;;
  analyze)  qbc e3-analyze --config e3.yaml "$@" || rc=$? ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
exit $rc
