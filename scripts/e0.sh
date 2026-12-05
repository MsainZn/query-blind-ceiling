#!/usr/bin/env bash
# E0: ceilings from labels only (CPU, minutes). Extra args are passed through, e.g. --set chunk=1024
source "$(dirname "$0")/common.sh"
qbc e0 "$@"
