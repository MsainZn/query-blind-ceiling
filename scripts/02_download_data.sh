#!/usr/bin/env bash
# Download raw datasets into $QBC_WORK/raw (resumable; never overwrites). Credentials via env vars:
#   KAGGLE_USERNAME / KAGGLE_KEY (or ~/.kaggle/kaggle.json)   BreakHis, CBIS-DDSM, RFMiD, VinDr-CXR PNG, CheXpert-small
#   PHYSIONET_USERNAME / PHYSIONET_PASSWORD                    only if vindr_cxr source.kind=physionet
#   CHEXPERT_SMALL_URL, BREAKHIS_URL                           optional direct links instead of Kaggle
#   PADCHEST_IMAGE_DIR                                         folder with PadChest PNGs (manual BIMCV download)
# Usage: bash scripts/02_download_data.sh [dataset ...]   (exit code 3 = some datasets still missing)
source "$(dirname "$0")/common.sh"
if [[ $# -gt 0 ]]; then qbc download-data --datasets "$@"; else qbc download-data; fi
