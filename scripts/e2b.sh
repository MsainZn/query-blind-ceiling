#!/usr/bin/env bash
# E2b: inference-time debiasing (subtract alpha * log(prior/R)), QB-Norm and NNN baselines.
source "$(dirname "$0")/common.sh"
qbc e2b "$@"
