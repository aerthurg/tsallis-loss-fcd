#!/usr/bin/env bash
# Upload the trained models and predictions to the Hugging Face Hub with the `hf` command-line tool.
#
# What is uploaded (about 10 GB, 1,654 files), keeping the repository's own folder layout so that
# tools/download_from_huggingface.sh puts every file back where the scripts expect it:
#
#   nnunet/res/Dataset501_BonnFCD/<trainer>/{plans.json, dataset.json, dataset_fingerprint.json}
#   nnunet/res/Dataset501_BonnFCD/<trainer>/fold_*/{checkpoint_final.pth, debug.json, progress.png,
#                                                    training_log_*.txt}
#   nnunet/res/Dataset501_BonnFCD/<trainer>/fold_*/validation/{*.nii.gz, summary.json}
#   nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_*/validation/*.npz
#       (probability maps of the default model, needed for the Bonn FROC curve)
#   nnunet/pred_ideas_baseline5f/{*.nii.gz, *.npz, *.json}
#       (five-model ensemble on IDEAS, with probability maps for the IDEAS FROC curve)
#   README.md (the model card)
#
# Not uploaded: the 5-epoch smoke test, checkpoint_best.pth (the paper uses the final checkpoints),
# the probability maps of the ablation runs, the *.pkl files nnU-Net writes beside its predictions,
# and any image derived from the source MRI.
#
# Usage, from anywhere (needs only the `hf` command and a write token):
#   hf auth login
#   bash tools/upload_to_huggingface.sh --dry-run          # list what would go up, send nothing
#   bash tools/upload_to_huggingface.sh                    # upload to aerthurg/tsallis-loss-fcd
#   bash tools/upload_to_huggingface.sh --repo user/name --private
#
# The files are gathered as links (no copies) in .hf_upload/ at the top of the repository and sent
# with `hf upload`, which splits a large folder into several commits and resumes where it stopped
# if the upload is interrupted: just run the script again. Delete .hf_upload/ once the upload has finished.
set -euo pipefail
shopt -s nullglob globstar

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO=aerthurg/tsallis-loss-fcd
PRIVATE=""
DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO=$2; shift 2 ;;
    --private) PRIVATE=--private; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
done

cd "$ROOT"
RES=nnunet/res/Dataset501_BonnFCD
DEFAULT=$RES/nnUNetTrainer__nnUNetPlans__3d_fullres
files=(
  $RES/*/plans.json $RES/*/dataset.json $RES/*/dataset_fingerprint.json
  $RES/*/fold_*/checkpoint_final.pth $RES/*/fold_*/debug.json $RES/*/fold_*/progress.png
  $RES/*/fold_*/training_log_*.txt
  $RES/*/fold_*/validation/*.nii.gz $RES/*/fold_*/validation/summary.json
  $DEFAULT/fold_*/validation/*.npz
  nnunet/pred_ideas_baseline5f/*.nii.gz nnunet/pred_ideas_baseline5f/*.npz nnunet/pred_ideas_baseline5f/*.json
)
keep=()
for f in "${files[@]}"; do
  case "$f" in *nnUNetTrainer_5epochs__*) continue ;; esac
  [ -f "$f" ] && keep+=("$f")
done
[ ${#keep[@]} -gt 0 ] || { echo "nothing to upload: $RES is empty (are the trained models in nnunet/res?)" >&2; exit 1; }

bytes=$(du -cbL "${keep[@]}" | tail -1 | cut -f1)
printf '%d files, %s GB from %s\n' "${#keep[@]}" "$(awk -v b="$bytes" 'BEGIN{printf "%.2f", b/1e9}')" "$ROOT"
printf '%d trained models (checkpoint_final.pth)\n' "$(printf '%s\n' "${keep[@]}" | grep -c 'checkpoint_final.pth$')"
if [ "$DRY_RUN" = 1 ]; then
  printf '%s\n' "${keep[@]}" | head -20 | sed 's/^/   /'; echo "   ..."
  exit 0
fi

command -v hf >/dev/null || { echo "the hf command was not found (pip install -U huggingface_hub, or see https://huggingface.co/docs/huggingface_hub/guides/cli)" >&2; exit 1; }
hf auth whoami >/dev/null 2>&1 || { echo "not logged in to Hugging Face: run 'hf auth login' with a token that has write access" >&2; exit 1; }

# Stage the selection as links in .hf_upload/: hard links where possible (same disk), else symbolic links.
STAGE=$ROOT/.hf_upload
mkdir -p "$STAGE"
for f in "${keep[@]}"; do
  dst=$STAGE/$f
  [ -e "$dst" ] && continue
  mkdir -p "$(dirname "$dst")"
  ln "$ROOT/$f" "$dst" 2>/dev/null || ln -s "$ROOT/$f" "$dst"
done

cat > "$STAGE/README.md" <<'CARD'
---
license: mit
tags: [medical-imaging, segmentation, nnU-Net, focal-cortical-dysplasia, MRI]
---
# nnU-Net models for focal cortical dysplasia type II (Bonn dataset)

Trained weights and predictions for the study "nnU-Net detects focal cortical dysplasia type II
with high specificity but limited sensitivity in internal and external validation".
Code, instructions and per-subject results: https://github.com/aerthurg/tsallis-loss-fcd

- `nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0..4`: the default
  nnU-Net v2 (3d_fullres, T1w + FLAIR) used for all main results, one model per cross-validation fold.
- The other trainer folders are the Tsallis-loss ablation and the post hoc runs (Supplementary Table S3).
- `nnunet/pred_ideas_baseline5f`: predictions of the five-fold ensemble on the IDEAS cohort.

Inputs must be preprocessed as in the repository (RAS+, N4, rigid FLAIR-to-T1w, HD-BET brain mask),
channel 0000 = T1w and 0001 = FLAIR. Research use only; not a medical device.
Training data: OpenNeuro ds004199 (CC0). External data: OpenNeuro ds005602 (CC0).
CARD

echo "uploading to https://huggingface.co/$REPO (resumable: run the script again if it stops)"
hf upload "$REPO" "$STAGE" . --repo-type model $PRIVATE --commit-message "Trained models and predictions"
echo "done: https://huggingface.co/$REPO"
echo "you can now delete $STAGE"
