#!/usr/bin/env bash
# beta_CF (the CF paper's popularity sensitivity, Eq. 7) for every finished E1/E2/E2b/E3 evaluation.
# Reads saved results only; writes results/beta_cf/beta_cf_<stamp>/. Safe to re-run at any time.
source "$(dirname "$0")/common.sh"
qbc beta-cf "$@"
