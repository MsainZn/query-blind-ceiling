#!/usr/bin/env bash
# Build versioned prepared datasets (manifest, labels, splits, 512px JPEG cache). Resumable.
# Usage: bash scripts/03_prepare_data.sh [dataset ...]     (QBC_PREP_WORKERS=16 for more processes)
source "$(dirname "$0")/common.sh"
W="${QBC_PREP_WORKERS:-8}"
if [[ $# -gt 0 ]]; then qbc prepare --workers "$W" --datasets "$@"; else qbc prepare --workers "$W"; fi
