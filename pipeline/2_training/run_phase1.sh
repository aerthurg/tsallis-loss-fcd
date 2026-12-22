#!/usr/bin/env bash
# =============================================================================
# Phase 1: six arms on fold 0, 1000 epochs each, batch_dice=True.
#   A nnUNetTrainer (stock Dice+CE, reference)
#   B nnUNetTrainerTsallis_q10  q=1.0  implementation control
#   F nnUNetTrainerTsallis_q15  q=1.5  mechanism control
#   C nnUNetTrainerTsallis_q07  q=0.7
#   D nnUNetTrainerTsallis_q05  q=0.5  fixed point of q_GCE = 1 - q_Tsallis
#   E nnUNetTrainerTsallis_q03  q=0.3
#
# Hardened against the failure that destroyed the first attempt: a GPU that
# falls off the bus used to make every remaining arm fail in seconds while the
# driver printed "PHASE 1 COMPLETE". Now each arm is preceded by a live GPU
# check, and any arm that exits non-zero, finishes implausibly fast, or fails
# to write its 34 validation predictions aborts the whole chain.
#
# The collapse watchdog is REPORT-ONLY by design. Escape-from-zero occurs later
# as q falls, so a kill threshold would make a collapse verdict an artefact of
# the threshold. Every reported arm runs the full budget.
# =============================================================================
set -uo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-12}

D501=Dataset501_BonnFCD
SPLIT_SHA=f20bf079d7626e9884c1a9eb8f915c3318c989b2f585a0c0be612bfdcc884ae4
ARMS=${ARMS:-"nnUNetTrainer nnUNetTrainerTsallis_q10 nnUNetTrainerTsallis_q15 nnUNetTrainerTsallis_q07 nnUNetTrainerTsallis_q05 nnUNetTrainerTsallis_q03"}
MIN_ARM_SECONDS=${MIN_ARM_SECONDS:-900}
SYNC=$RUNS
DRIVER=$LOGS/drivers/phase1_driver.log

log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a "$DRIVER"; }
die(){ [ "$DRY_RUN" = 1 ] && { echo "  (check skipped in dry run: $1)" >&2; return 0; }; log "ABORT: $*"; exit "${2:-1}"; }

gpu_ok(){
  python - <<'PY' >/dev/null 2>&1
import sys, torch
try:
    assert torch.cuda.is_available()
    a = torch.randn(512, 512, device="cuda")
    (a @ a).sum().item()
    torch.cuda.synchronize()
except Exception:
    sys.exit(1)
PY
}

# -- preflight: frozen assets, before any GPU time ----------------------------
log "PREFLIGHT"
s=$(sha256sum "$nnUNet_preprocessed/$D501/splits_final.json" | cut -d' ' -f1)
[ "$s" = "$SPLIT_SHA" ] || die "splits_final.json changed: $s"
python - <<PY || die "batch_dice is not True in the installed plan"
import json, sys
p = json.load(open("$nnUNet_preprocessed/$D501/nnUNetPlans.json"))
sys.exit(0 if p["configurations"]["3d_fullres"]["batch_dice"] is True else 1)
PY
python "$S2/provenance_gate.py" >>"$DRIVER" 2>&1 || die "provenance gate failed"
gpu_ok || die "no usable GPU at preflight" 2
log "PREFLIGHT PASSED  splits=$s  batch_dice=True  provenance gate ok"

# -- arms ---------------------------------------------------------------------
for TR in $ARMS; do
  OUT=$nnUNet_results/$D501/${TR}__nnUNetPlans__3d_fullres/fold_0
  if [ -f "$OUT/checkpoint_final.pth" ] && [ -d "$OUT/validation" ]; then
    log "SKIP $TR (already complete with validation predictions)"
    continue
  fi
  gpu_ok || die "GPU unavailable before $TR - chain stopped, nothing burned" 2

  RESUME=""; [ -f "$OUT/checkpoint_latest.pth" ] && RESUME="--c" && log "$TR resuming from checkpoint_latest.pth"
  log "START $TR${RESUME:+ (resume)}"
  mkdir -p "$OUT"
  python "$S2/collapse_watchdog.py" --folder "$OUT" --patience 45 --grace 45 --poll 300 \
      >"$LOGS/training/watchdog_$TR.log" 2>&1 &
  WD=$!
  t0=$(date +%s)
  nnUNetv2_train 501 3d_fullres 0 -tr "$TR" --npz $RESUME >"$LOGS/training/train_$TR.log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  kill "$WD" 2>/dev/null || true
  [ "$DRY_RUN" = 1 ] && continue

  [ "$rc" -eq 0 ] || die "$TR exited $rc after ${dt}s - see $LOGS/training/train_$TR.log" 3
  [ "$dt" -ge "$MIN_ARM_SECONDS" ] || die "$TR finished in ${dt}s, below the ${MIN_ARM_SECONDS}s floor - treating as a silent failure" 4
  n=$(ls "$OUT/validation"/*.nii.gz 2>/dev/null | wc -l)
  [ "$n" -eq 34 ] || die "$TR wrote $n/34 validation predictions" 5

  mkdir -p "$SYNC/$TR"
  cp "$LOGS/training/train_$TR.log" "$SYNC/$TR/" 2>/dev/null || true
  cp "$OUT"/training_log_*.txt "$OUT/progress.png" "$SYNC/$TR/" 2>/dev/null || true
  cp "$OUT/validation/summary.json" "$SYNC/$TR/" 2>/dev/null || true
  log "END $TR  rc=0  ${dt}s  validation=$n/34  synced to $SYNC/$TR"
done

log "PHASE 1 COMPLETE - all arms verified with 34 validation predictions each"
