#!/usr/bin/env bash
# E1: query-blind rankers. The learned heads need E2 features (run scripts/e2.sh extract first).
source "$(dirname "$0")/common.sh"
qbc e1 "$@"
