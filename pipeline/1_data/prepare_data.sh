#!/usr/bin/env bash
# =============================================================================
# FCD / Tsallis study - Stage 1: data download, preprocessing and set-up, from scratch.
#
# Reuses EXACTLY two frozen assets (config/frozen/):
#   nnUNetPlans.json   sha256 cecbc189b49cdda3c81930c1ec798630a6099b8f836970efa8a08674fad80f05
#   splits_final.json  sha256 f20bf079d7626e9884c1a9eb8f915c3318c989b2f585a0c0be612bfdcc884ae4
# Everything else - source data, N4, co-registration, nnU-Net raw, nnU-Net
# preprocessed - is rebuilt here.
#
# No training happens in this script. It ends at a 1-epoch smoke test.
# =============================================================================
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-12}
WORKERS=${WORKERS:-14}          # ANTs preprocessing processes
ITK_THREADS=${ITK_THREADS:-4}   # ITK threads per worker (pinned for reproducibility)
NPROC_PRE=${NPROC_PRE:-12}      # nnU-Net preprocessing processes

D501=Dataset501_BonnFCD; D502=Dataset502_IDEAS
PLAN_SHA=cecbc189b49cdda3c81930c1ec798630a6099b8f836970efa8a08674fad80f05
SPLIT_SHA=f20bf079d7626e9884c1a9eb8f915c3318c989b2f585a0c0be612bfdcc884ae4

log(){ echo "[$(date -u +%H:%M:%S)] == $*"; }
die(){ [ "$DRY_RUN" = 1 ] && { echo "  (check skipped in dry run: $1)" >&2; return 0; }; echo "ABORT: $*" >&2; exit 1; }
sha(){ sha256sum "$1" | cut -d' ' -f1; }

mkdir -p "$FCD_SRC" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

# -- 0. environment -----------------------------------------------------------
log "step 0  environment"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "cores: $(nproc --all)"; free -g | head -2
python - <<'PY'
import torch, nnunetv2, nibabel, ants, SimpleITK, HD_BET
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "no CUDA device"
print("gpu", torch.cuda.get_device_name(0))
print("nnunetv2 ok, antspy ok, HD-BET ok, nibabel", nibabel.__version__)
PY

# -- 1. fetch -----------------------------------------------------------------
log "step 1  fetch OpenNeuro sources"
bash "$S1/fetch_source.sh"

# -- 2. GATE: source byte-identity -------------------------------------------
log "step 2  GATE source byte-identity (1272 files)"
python "$S1/verify_source.py" --src "$FCD_SRC" --manifest "$MANIFEST/transfer_manifest.csv" \
  || die "source manifest gate failed - see the listing above"

# -- 3. preprocessing: N4 + rigid FLAIR->T1w, identical for both datasets -----
log "step 3  preprocess Bonn ($WORKERS workers x $ITK_THREADS ITK threads)"
python "$S1/preprocess_symmetric.py" --dataset bonn  --cohort "$COHORT/cohort_bonn.csv" \
  --src "$FCD_SRC" --out "$nnUNet_raw" --workers "$WORKERS" --itk-threads "$ITK_THREADS" \
  2>&1 | tee "$LOGS/preprocessing/preprocess_bonn.log"
log "step 3  preprocess IDEAS"
python "$S1/preprocess_symmetric.py" --dataset ideas --cohort "$COHORT/cohort_ideas.csv" \
  --src "$FCD_SRC" --out "$nnUNet_raw" --workers "$WORKERS" --itk-threads "$ITK_THREADS" \
  2>&1 | tee "$LOGS/preprocessing/preprocess_ideas.log"

# -- 3b. symmetric skull-stripping -------------------------------------------
# MUST run after preprocess_symmetric.py and BEFORE the fingerprint: the frozen plan's
# fingerprint and intensity normalisation were derived from skull-stripped volumes, so a
# fingerprint taken on skulled data would both corrupt the comparison and mismatch the plan.
# One HD-BET predictor instance over both cohorts; the mask comes from T1w and is applied
# to both channels so the two datasets cannot differ in extracranial coverage. Labels are
# NOT masked - lesion voxels outside the brain mask are reported as label_retention_in_brain.
# Also persists $nnUNet_raw/brainmasks, which external FP counting needs later.
log "step 3b  HD-BET skull-stripping, both cohorts, one predictor"
python "$S1/skullstrip_pass.py" --raw "$nnUNet_raw" \
  --datasets "$D501" "$D502" --device cuda --out "$TABLES/qc/qc_skullstrip.csv" \
  2>&1 | tee "$LOGS/preprocessing/skullstrip.log"
python - <<PY || die "skull-strip QC failed"
import pandas as pd
q = pd.read_csv("$TABLES/qc/qc_skullstrip.csv")
print(f"skull-stripped {len(q)} volumes; brain_frac {q.brain_frac.min():.3f}-{q.brain_frac.max():.3f}")
assert len(q) == 286, f"expected 286 volumes (170 Bonn + 116 IDEAS), got {len(q)}"
if "label_retention_in_brain" in q:
    r = q["label_retention_in_brain"].dropna()
    print(f"label retention over {len(r)} labelled cases: min {r.min():.4f}, mean {r.mean():.4f}")
    assert r.min() > 0.90, f"HD-BET clipped annotated lesion: min retention {r.min():.4f}"
PY

# -- 4. healthy-control labels and dataset.json -------------------------------
log "step 4  all-zero labels for healthy controls, then dataset.json"
python "$S1/make_hc_labels.py"
python "$S1/make_dataset_json.py" --stage json

n_img=$(ls "$nnUNet_raw/$D501/imagesTr"/*_0000.nii.gz | wc -l)
n_lab=$(ls "$nnUNet_raw/$D501/labelsTr"/*.nii.gz      | wc -l)
[ "$n_img" -eq 170 ] || die "Bonn imagesTr has $n_img cases, expected 170"
[ "$n_lab" -eq 170 ] || die "Bonn labelsTr has $n_lab cases, expected 170"
log "step 4  Bonn raw verified: $n_img images / $n_lab labels"

# -- 5. GATE: the two frozen assets are the ones we think they are ------------
log "step 5  verify the frozen assets before they are installed"
[ "$(sha "$FROZEN/nnUNetPlans.json")"  = "$PLAN_SHA"  ] || die "frozen nnUNetPlans.json hash mismatch"
[ "$(sha "$FROZEN/splits_final.json")" = "$SPLIT_SHA" ] || die "frozen splits_final.json hash mismatch"
python - <<PY
import json
p = json.load(open("$FROZEN/nnUNetPlans.json"))
bd = p["configurations"]["3d_fullres"]["batch_dice"]
assert bd is True, f"batch_dice is {bd}, expected True (the approved amendment)"
print("frozen plan: batch_dice =", bd,
      "| patch", p["configurations"]["3d_fullres"]["patch_size"],
      "| batch", p["configurations"]["3d_fullres"]["batch_size"])
PY

# -- 6. fingerprint, then compare to the frozen one ---------------------------
log "step 6  extract fingerprint (also verifies dataset integrity)"
nnUNetv2_extract_fingerprint -d 501 --verify_dataset_integrity -np "$NPROC_PRE"
log "step 6  compare new fingerprint against the frozen one"
python "$S1/compare_fingerprint.py" \
  --new    "$nnUNet_preprocessed/$D501/dataset_fingerprint.json" \
  --frozen "$FROZEN/dataset_fingerprint.json" \
  2>&1 | tee "$LOGS/preprocessing/fingerprint_compare.log"

# -- 7. install the frozen assets, then preprocess ----------------------------
# nnUNetv2_plan_experiment is NEVER run: the plan is reused verbatim, not re-derived.
log "step 7  install frozen plan and split, then run nnU-Net preprocessing"
cp "$FROZEN/nnUNetPlans.json" "$nnUNet_preprocessed/$D501/nnUNetPlans.json"
( cd "$FROZEN" && python "$S1/make_dataset_json.py" --stage splits )   # installs + hash-verifies
nnUNetv2_preprocess -d 501 -c 3d_fullres -plans_name nnUNetPlans -np "$NPROC_PRE"
[ "$(sha "$nnUNet_preprocessed/$D501/nnUNetPlans.json")"  = "$PLAN_SHA"  ] || die "plan changed during preprocessing"
[ "$(sha "$nnUNet_preprocessed/$D501/splits_final.json")" = "$SPLIT_SHA" ] || die "split changed during preprocessing"
log "step 7  frozen assets still intact after preprocessing"

# -- 8. trainers and provenance gate ------------------------------------------
log "step 8  install Tsallis trainers and run the provenance gate"
python "$S2/install_trainers.py"
python -m pytest -q "$TESTS/test_tsallis_loss.py" "$TESTS/test_eval_modules.py"
python "$S2/provenance_gate.py"

# -- 9. smoke test -------------------------------------------------------------
log "step 9  1-epoch smoke test on arm A (fold 0)"
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_1epoch --npz 2>&1 | tee "$LOGS/training/smoke_test.log"
grep -q "batch_dice.*True" "$LOGS/training/smoke_test.log" \
  || echo "WARNING: could not confirm batch_dice=True in the smoke-test header; check it by hand"

log "STAGE 1 COMPLETE - ready for stage 2 (training)"
