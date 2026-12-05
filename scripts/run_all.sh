#!/usr/bin/env bash
# Every step in order. Each step skips finished work, so re-running continues where it stopped.
# One failing dataset, encoder or run never stops the night: it is logged, the rest carries on, and the end
# lists everything that failed. Re-running the same command retries only what is missing.
# Before the first experiment step, a preflight check (GPU, datasets, features, disk) stops the run if it
# could not finish, before anything is written.
# Usage: bash scripts/run_all.sh [--from STEP] [--only STEP] [--no-preflight] [--stop-on-error]
#   steps: install weights data prepare e0 e2x e1 e2 e2b e3head e3headpair e3 e3pair beta e4 e5 e6 e7
source "$(dirname "$0")/common.sh"   # QBC_WORK check, environment, and one log for the whole run
set +e                                # failures are handled per step below
HERE="$CODE_DIR/scripts"
STEPS=(install weights data prepare e0 e2x e1 e2 e2b e3head e3headpair e3 e3pair beta e4 e5 e6 e7)
EXPERIMENTS=" e0 e2x e1 e2 e2b e3head e3headpair e3 e3pair beta e4 e5 e6 e7 "
FROM="${STEPS[0]}"; ONLY=""; PREFLIGHT=1; STOP_ON_ERROR=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --no-preflight) PREFLIGHT=0; shift ;;
    --stop-on-error) STOP_ON_ERROR=1; shift ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
done
if [[ " ${STEPS[*]} " != *" $FROM "* ]]; then echo "unknown step $FROM (steps: ${STEPS[*]})"; exit 2; fi
run_step() {
  case "$1" in
    install) bash "$HERE/00_install.sh" ;;
    weights) bash "$HERE/01_download_weights.sh" ;;
    data)    bash "$HERE/02_download_data.sh" ;;
    prepare) bash "$HERE/03_prepare_data.sh" ;;
    e0)      bash "$HERE/e0.sh" ;;
    e2x)     bash "$HERE/e2.sh" extract ;;
    e1)      bash "$HERE/e1.sh" ;;
    e2)      bash "$HERE/e2.sh" eval ;;
    e2b)     bash "$HERE/e2b.sh" ;;
    e3head)  bash "$HERE/e3.sh" head ;;
    e3headpair) bash "$HERE/e3.sh" head-pair ;;
    e3)      bash "$HERE/e3.sh" finetune ;;
    e3pair)  bash "$HERE/e3.sh" finetune-pair ;;
    beta)    bash "$HERE/beta_cf.sh" ;;
    e4)      bash "$HERE/e4.sh" ;;
    e5)      bash "$HERE/e5.sh" ;;
    e6)      bash "$HERE/e6.sh" ;;
    e7)      bash "$HERE/e7.sh" ;;
  esac
}
START="$(date -u +%Y%m%dT%H%M%SZ)"
FAILED=()
checked=0
started=0
for s in "${STEPS[@]}"; do
  [[ "$s" == "$FROM" ]] && started=1
  [[ $started -eq 1 ]] || continue
  [[ -n "$ONLY" && "$s" != "$ONLY" ]] && continue
  if [[ $PREFLIGHT -eq 1 && $checked -eq 0 && "$EXPERIMENTS" == *" $s "* ]]; then
    checked=1
    qbc preflight; pf=$?
    if [[ $pf -eq 4 ]]; then
      echo "######## preflight found a problem that would stop the run later (see PROBLEM above). Nothing was started."
      echo "######## Fix it and re-run, or skip the check with: bash scripts/run_all.sh --from $s --no-preflight"
      exit 4
    elif [[ $pf -ne 0 ]]; then
      echo "!! preflight itself failed (exit $pf); continuing without it"
    fi
  fi
  echo "######## step: $s  ($(date -u))"
  run_step "$s"; rc=$?
  if [[ $rc -ne 0 ]]; then
    FAILED+=("$s")
    if [[ "$s" == "install" || $STOP_ON_ERROR -eq 1 ]]; then
      echo "######## step $s FAILED (exit $rc). Fix the cause, then resume with: bash scripts/run_all.sh --from $s"
      exit 1
    fi
    echo "######## step $s finished with failures (exit $rc); the rest of it completed. Continuing with the next step."
  fi
done
echo
if [[ ${#FAILED[@]} -eq 0 ]]; then
  echo "######## all steps finished with no failures ($(date -u)). Log: $LOG_FILE"
  exit 0
fi
echo "######## all steps ran ($(date -u)); steps with failures: ${FAILED[*]}"
qbc failures --since "$START"
echo "######## Fix the causes above, then run the same command again: only the missing work is redone. Log: $LOG_FILE"
exit 1
