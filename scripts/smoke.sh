#!/usr/bin/env bash
# Smoke test on the real data and the real GPU: every step of run_all, tiny and fast, before the long run.
#   * every dataset becomes a seeded random subset of about $QBC_SMOKE_N images (default 200), prepared from
#     the real downloads in $QBC_WORK/raw (read only),
#   * the real encoder weights in $QBC_WORK/weights (read only), the real batch sizes and data loader workers,
#   * 1-2 epochs, seed 0, few bootstrap resamples.
# Everything it writes goes to a new folder $QBC_WORK/smoke/<time>/, so real runs and results are never
# touched or mixed into summary tables. That folder can be deleted afterwards.
# Usage: bash scripts/smoke.sh        (about 15-30 min on one GPU; ends with PASSED or a list of failures)
source "$(dirname "$0")/common.sh"
set +e; set -f   # no glob expansion of the [..] in --set values
REAL="$QBC_WORK"
export QBC_RAW="$REAL/raw" TORCH_HOME HF_HOME   # common.sh pointed the weight caches at the real work dir
export QBC_SMOKE_N="${QBC_SMOKE_N:-200}"
SMOKE="$REAL/smoke/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$SMOKE"
export QBC_WORK="$SMOKE"
echo "== smoke test: ~$QBC_SMOKE_N images per dataset | raw: $QBC_RAW | weights: $TORCH_HOME, $HF_HOME | writes to: $SMOKE"

"${UV_RUN[@]}" python -c "
import sys, torch
ok = torch.cuda.is_available()
print('GPU:', torch.cuda.get_device_name(0) if ok else 'NONE (PyTorch sees no CUDA GPU)', '| torch', torch.__version__)
sys.exit(0 if ok else 1)" || { [[ "${QBC_ALLOW_CPU:-0}" == "1" ]] || { echo "smoke test stopped: no GPU (QBC_ALLOW_CPU=1 to run on the CPU)"; exit 4; }; }

B="--set eval.n_boot=20"
E3="--set seeds=[0] --set n_train_queries=100 --set eval_loss_queries=64 --set beta_cf_n_boot=10 --set eval_every_epochs=1 --set ckpt_every_epochs=1 $B"
FAILED=()
T0=$SECONDS
step() {  # step NAME qbc-args...
  local name="$1"; shift
  local t=$SECONDS
  echo; echo "######## smoke step: $name"
  qbc "$@"; local rc=$?
  if [[ $rc -ne 0 ]]; then FAILED+=("$name"); echo "######## smoke step $name: FAILED (exit $rc)"; fi
  echo "######## smoke step $name: $((SECONDS - t)) s"
}
step prepare     prepare --workers "${QBC_PREP_WORKERS:-8}"
step e0          e0
step e2x         e2-extract
step e1          e1 --set n_train_queries=100 --set folds=3 --set "convergence_Ks=[16,64]" --set convergence_draws=1 $B
step e2          e2-eval --set n_train_queries=100 $B
step e2b         e2b --set n_train_queries=100 --set querybank_size=100 --set "alphas=[0,1.0]" --set "qbnorm_betas=[10]" $B
step e3head      e3 --config e3_head.yaml --set epochs=2 $E3
step e3headpair  e3 --config e3_head.yaml --set anchor_law=pair --set epochs=2 $E3
step e3head-analyze e3-analyze --config e3_head.yaml --set mode=head $B
step e3          e3 --config e3.yaml --set epochs=1 --set "samplers=[uniform,inbatch]" $E3
step e3pair      e3 --config e3.yaml --set anchor_law=pair --datasets cbis_ddsm rfmid --set epochs=1 --set "samplers=[uniform,inbatch]" $E3
step e3-analyze  e3-analyze --config e3.yaml --set mode=finetune $B
step beta        beta-cf --set n_boot=20
step e4          e4 --set n_boot=20
step e5          e5 --set n_images=3 --set n_figure=2 --set steps=5 --set n_inits=1

echo
echo "######## smoke test took $(( (SECONDS - T0) / 60 )) min; output in $SMOKE"
if [[ ${#FAILED[@]} -eq 0 ]]; then
  echo "######## SMOKE TEST PASSED: every step ran on every prepared dataset. Next: bash scripts/run_all.sh --from e0"
  echo "######## (the smoke folder is separate from real results and can be deleted)"
  exit 0
fi
echo "######## SMOKE TEST FAILED in: ${FAILED[*]}"
qbc failures
echo "######## Full tracebacks are in this log: $LOG_FILE"
exit 1
