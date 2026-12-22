#!/usr/bin/env bash
# Tier 1 remediation runs - DECLARED POST HOC ROBUSTNESS CHECKS, approved 2026-12-07.
#
# Five runs, frozen list, read-outs fixed in advance:
#   1. nnUNetTrainer_200epochs        fold 0 - matched-budget stock baseline
#   2. nnUNetTrainerBal_200epochs     fold 0 - balanced sampler on the STOCK baseline,
#                                              the control that excludes "the sampler just
#                                              improves everything"
#   3. nnUNetTrainerTsallis_q07_200   fold 1 \
#   4. nnUNetTrainerTsallis_q05_200   fold 1  > does collapse onset replicate on an
#   5. nnUNetTrainerTsallis_q03_200   fold 1 /  independent split?
#
# This is a SEPARATE script from run_posthoc_and_folds.sh on purpose. That driver is mid-run and
# bash reads a script incrementally, so editing it in place risks corrupting execution and
# stopping it would discard hours of the promoted 1000-epoch run. These runs are not due until
# the baseline folds finish, so this script simply waits for the other driver's terminal line.
#
# escape_check.py is NOT modified; the sustained criterion is used exactly as it stands.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-8}

LOG=$LOGS/drivers/tier1_driver.log
PH=$TABLES/trainability
SYNC=$RUNS
mkdir -p "$PH" "$SYNC"
ts() { date -u +%FT%TZ; }
say() { echo "[$(ts)] $*" | tee -a "$LOG"; }

MIN_ARM_SECONDS_200=8000

# On the training container this driver waited for the post hoc driver to finish.
# Set WAIT_FOR_PHASE2=1 to keep that behaviour; by default it checks and stops if not.
if [ "${WAIT_FOR_PHASE2:-0}" = 1 ]; then
  say "TIER 1 DRIVER ARMED; waiting for 'PHASE 2 COMPLETE' in the post hoc driver log"
  while ! grep -q "PHASE 2 COMPLETE" "$LOGS/drivers/posthoc_driver.log" 2>/dev/null; do
    sleep 180
  done
elif [ "$DRY_RUN" != 1 ] && [ ! -f "$nnUNet_results/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_4/validation/summary.json" ]; then
  say "ABORT: baseline folds 1-4 are not finished (run pipeline/2_training/run_posthoc_and_folds.sh first)"; exit 2
fi
say "baseline 5-fold complete; starting Tier 1 remediation runs"

run_arm() {                                   # $1 trainer  $2 fold  $3 min_seconds
  local tr="$1" fold="$2" minsec="$3" t0 t1 rc n src
  src="$nnUNet_results/Dataset501_BonnFCD/${tr}__nnUNetPlans__3d_fullres/fold_${fold}"
  if [ -f "$src/validation/summary.json" ]; then
    say "SKIP $tr fold $fold (already complete)"; return 0
  fi
  say "START $tr fold $fold"
  python - <<'GPUCHK' || { say "ABORT: GPU check failed before $tr"; exit 3; }
import torch
assert torch.cuda.is_available(), "cuda unavailable"
a = torch.randn(2048, 2048, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
GPUCHK
  t0=$(date +%s)
  nnUNetv2_train 501 3d_fullres "$fold" -tr "$tr" --npz \
      > "$LOGS/training/train_${tr}_f${fold}.log" 2>&1
  rc=$?
  t1=$(date +%s)
  [ "$DRY_RUN" = 1 ] && return 0
  n=$(ls "$src/validation"/*.nii.gz 2>/dev/null | wc -l)
  say "END $tr fold $fold  rc=$rc  $((t1-t0))s  validation=${n}/34"
  if [ "$rc" -ne 0 ] || [ $((t1-t0)) -lt "$minsec" ] || [ "$n" -ne 34 ]; then
    say "ABORT: $tr failed its completion guards (rc=$rc, secs=$((t1-t0)), val=$n)"
    exit 4
  fi
  mkdir -p "$SYNC/${tr}_f${fold}"
  cp "$src"/training_log_*.txt "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
  cp "$src/progress.png" "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
  cp "$src/validation/summary.json" "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
  python "$S2/escape_check.py" --trainer "$tr" --fold "$fold" \
         --out "$PH/${tr}_f${fold}_escape.json" >> "$LOG" 2>&1 || true
}

# ---- matched-budget comparators, fold 0 ----
run_arm "nnUNetTrainer_200epochs"    0 "$MIN_ARM_SECONDS_200"
run_arm "nnUNetTrainerBal_200epochs" 0 "$MIN_ARM_SECONDS_200"
say "TIER 1 STAGE A COMPLETE (matched-budget baselines, fold 0)"

# ---- fold-1 replication of the three collapsed arms ----
for tr in nnUNetTrainerTsallis_q07_200 nnUNetTrainerTsallis_q05_200 nnUNetTrainerTsallis_q03_200; do
  run_arm "$tr" 1 "$MIN_ARM_SECONDS_200"
done
say "TIER 1 STAGE B COMPLETE (fold-1 collapse replication)"
say "TIER 1 COMPLETE - all five remediation runs done; IDEAS external validation is next"
