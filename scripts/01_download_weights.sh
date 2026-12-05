#!/usr/bin/env bash
# Download every encoder's weights into $QBC_WORK/weights and write a sha256 manifest.
# Usage: bash scripts/01_download_weights.sh [encoder ...]
source "$(dirname "$0")/common.sh"
if [[ $# -gt 0 ]]; then qbc download-weights --encoders "$@"; else qbc download-weights; fi
