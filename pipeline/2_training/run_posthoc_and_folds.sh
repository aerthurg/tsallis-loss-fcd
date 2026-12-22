#!/usr/bin/env bash
# Post hoc mechanism tests + Phase 2 baseline folds, chained so the GPU never idles.
#
# DECLARED POST HOC. Stages 1 and 2 are not part of the pre-registered Phase 1 design.
# Order, fixed in advance:
#   0. wait for the Phase 1 chain to finish its last arm (nnUNetTrainerTsallis_q03)
#   1. five q=0.7 seed repeats, 200 epochs each     -> measured SUSTAINED escape RATE
#   2. balanced-sampler rescue ladder q=0.7/0.5/0.3 -> 200 epochs each
#   3. confirmation tier: 3 seeded runs each at q=0.5 (s201-203) and q=0.3 (s301-303),
#      200 epochs, stock sampling. Placed BEFORE the promotion because it protects the
#      paper's primary finding, whereas the promotion is a contingent secondary test.
#   4. promotion: AT MOST ONE escaping balanced config to a full 1000-epoch run,
#      the LOWEST q that escaped. Rule applied programmatically, no human choice.
#   5. Phase 2: baseline folds 1-4 (fold 0 already trained).
# Nothing here touches Dataset502_IDEAS.
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-8}

LOG=$LOGS/drivers/posthoc_driver.log
export PH=$TABLES/trainability
SYNC=$RUNS
mkdir -p "$PH" "$SYNC"
ts() { date -u +%FT%TZ; }
say() { echo "[$(ts)] $*" | tee -a "$LOG"; }

# 200-epoch probe budget, not 50: Phase 1 arm F escaped at epoch 4 and collapsed at
# epoch 95, so a 50-epoch probe would have scored it as rescued. 200 epochs clears the
# only observed late-collapse epoch; it cannot exclude a collapse later still.
MIN_ARM_SECONDS_200=8000      # 200 epochs at ~57 s cannot finish faster than this
MIN_ARM_SECONDS_1000=20000

# ---------------------------------------------------------------- 0. wait for Phase 1
# On the training container this driver was started while Phase 1 was still running and
# waited for it. Set WAIT_FOR_PHASE1=1 to keep that behaviour; by default it checks that
# Phase 1 is finished and stops if it is not.
if [ "${WAIT_FOR_PHASE1:-0}" = 1 ]; then
  say "POSTHOC DRIVER ARMED; waiting for Phase 1 arm F (nnUNetTrainerTsallis_q03) to end"
  while ! grep -q "END nnUNetTrainerTsallis_q03" "$LOGS/drivers/phase1_driver.log" 2>/dev/null; do
    sleep 120
  done
elif [ "$DRY_RUN" != 1 ] && [ ! -f "$nnUNet_results/Dataset501_BonnFCD/nnUNetTrainerTsallis_q03__nnUNetPlans__3d_fullres/fold_0/validation/summary.json" ]; then
  say "ABORT: Phase 1 is not finished (run stage 2 from the start: ./reproduce.sh train)"; exit 2
fi
say "Phase 1 chain complete; starting post hoc stage 1"

run_arm() {                                   # $1 trainer  $2 fold  $3 min_seconds
  local tr="$1" fold="$2" minsec="$3" t0 t1 rc n
  if [ -f "$nnUNet_results/Dataset501_BonnFCD/${tr}__nnUNetPlans__3d_fullres/fold_${fold}/validation/summary.json" ]; then
    say "SKIP $tr fold $fold (already complete)"; return 0
  fi
  say "START $tr fold $fold"
  python - <<'GPUCHK' || { say "ABORT: GPU check failed before $tr"; exit 3; }
import torch, sys
assert torch.cuda.is_available(), "cuda unavailable"
a = torch.randn(2048, 2048, device="cuda"); (a @ a).sum().item(); torch.cuda.synchronize()
GPUCHK
  t0=$(date +%s)
  # errexit stays OFF for the whole driver; every failure below is checked explicitly,
  # so a benign non-zero (an empty glob, a missing optional file) cannot kill the chain.
  nnUNetv2_train 501 3d_fullres "$fold" -tr "$tr" --npz \
      > "$LOGS/training/train_${tr}_f${fold}.log" 2>&1
  rc=$?
  t1=$(date +%s)
  [ "$DRY_RUN" = 1 ] && return 0
  n=$(ls "$nnUNet_results/Dataset501_BonnFCD/${tr}__nnUNetPlans__3d_fullres/fold_${fold}/validation"/*.nii.gz 2>/dev/null | wc -l)
  say "END $tr fold $fold  rc=$rc  $((t1-t0))s  validation=${n}/34"
  if [ "$rc" -ne 0 ] || [ $((t1-t0)) -lt "$minsec" ] || [ "$n" -ne 34 ]; then
    say "ABORT: $tr failed its completion guards (rc=$rc, secs=$((t1-t0)), val=$n)"
    exit 4
  fi
  local src="$nnUNet_results/Dataset501_BonnFCD/${tr}__nnUNetPlans__3d_fullres/fold_${fold}"
  mkdir -p "$SYNC/${tr}_f${fold}"
  cp "$src"/training_log_*.txt "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
  cp "$src/progress.png" "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
  cp "$src/validation/summary.json" "$SYNC/${tr}_f${fold}/" 2>/dev/null || true
}

# ------------------------------------------------- 1. q=0.7 seed repeats (escape rate)
for s in 101 102 103 104 105; do
  run_arm "nnUNetTrainerTsallis_q07_200_s${s}" 0 "$MIN_ARM_SECONDS_200"
  python "$S2/escape_check.py" --trainer "nnUNetTrainerTsallis_q07_200_s${s}" \
         --out "$PH/nnUNetTrainerTsallis_q07_200_s${s}_escape.json" >> "$LOG" 2>&1 || true
done
say "STAGE 1 COMPLETE (q=0.7 seed repeats)"

# ------------------------------------------------- 2. balanced-sampler rescue ladder
for tr in nnUNetTrainerTsallisBal_q07_200 nnUNetTrainerTsallisBal_q05_200 nnUNetTrainerTsallisBal_q03_200; do
  run_arm "$tr" 0 "$MIN_ARM_SECONDS_200"
  python "$S2/escape_check.py" --trainer "$tr" --out "$PH/${tr}_escape.json" >> "$LOG" 2>&1 || true
done
say "STAGE 2 COMPLETE (balanced rescue ladder)"

# ------------------------------------------------- 3. confirmation tier (q=0.5, q=0.3)
# Unequal depth by design: q=0.7 got n=6 because it contradicted itself in our own prior
# runs; q=0.5 and q=0.3 behaved consistently and get n=3 only to rule out a seed accident.
# No cross-q escape-rate comparison is made from these.
for tr in nnUNetTrainerTsallis_q05_200_s201 nnUNetTrainerTsallis_q05_200_s202 \
          nnUNetTrainerTsallis_q05_200_s203 nnUNetTrainerTsallis_q03_200_s301 \
          nnUNetTrainerTsallis_q03_200_s302 nnUNetTrainerTsallis_q03_200_s303; do
  run_arm "$tr" 0 "$MIN_ARM_SECONDS_200"
  python "$S2/escape_check.py" --trainer "$tr" --out "$PH/${tr}_escape.json" >> "$LOG" 2>&1 || true
done
say "STAGE 3 COMPLETE (confirmation tier q=0.5 and q=0.3)"

# ------------------------------------------------- 4. promotion rule (at most one)
PROMOTE=$(python - <<'PY'
import json, os
ph = os.environ["PH"]
# lowest q first: the lowest q that escaped is the strongest form of the mechanism claim
ladder = [("nnUNetTrainerTsallisBal_q03_200", "nnUNetTrainerTsallisBal_q03"),
          ("nnUNetTrainerTsallisBal_q05_200", "nnUNetTrainerTsallisBal_q05"),
          ("nnUNetTrainerTsallisBal_q07_200", "nnUNetTrainerTsallisBal_q07")]
for probe, full in ladder:
    p = os.path.join(ph, probe + "_escape.json")
    if os.path.exists(p) and json.load(open(p)).get("escaped") is True:
        print(full); break
else:
    print("")
PY
)
if [ -n "$PROMOTE" ]; then
  say "PROMOTION: $PROMOTE escaped at the lowest q; running one full 1000-epoch run"
  run_arm "$PROMOTE" 0 "$MIN_ARM_SECONDS_1000"
  say "PROMOTION COMPLETE: $PROMOTE"
else
  say "PROMOTION: no balanced screen escaped; no rescued arm is promoted"
fi

# ------------------------------------------------- 5. Phase 2: baseline folds 1-4
say "PHASE 2 START: baseline nnUNetTrainer folds 1-4 (fold 0 already trained)"
for fold in 1 2 3 4; do
  run_arm "nnUNetTrainer" "$fold" "$MIN_ARM_SECONDS_1000"
done
say "PHASE 2 COMPLETE: baseline 5-fold available; IDEAS external validation is the next step"
say "DRIVER FINISHED"
