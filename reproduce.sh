#!/usr/bin/env bash
# One entry point for the whole study.
#
#   ./reproduce.sh analysis   stage 4: rebuild every table and figure from the stored results (no GPU)
#   ./reproduce.sh data       stage 1: download, check and preprocess both datasets (GPU for brain extraction)
#   ./reproduce.sh train      stage 2: all 30 training runs, about 235 GPU-hours on an RTX 3090
#   ./reproduce.sh evaluate   stage 3: evaluate every model, including inference on IDEAS
#   ./reproduce.sh all        data, train, evaluate, analysis, in that order
#   ./reproduce.sh test       unit tests (pytest; tests whose requirements are absent are skipped)
#
#   DRY_RUN=1 ./reproduce.sh all     print every command of stages 1-3 without running anything
#
# Each stage checks that the one before it has finished. See README.md and pipeline/README.md.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
P=$ROOT/pipeline
DRY_RUN=${DRY_RUN:-0}; export DRY_RUN
stage() { echo; echo "=== $* ==="; }

data()     { stage "stage 1: data";       bash "$P/1_data/prepare_data.sh"; }
train()    { stage "stage 2: training (Phase 1, six arms on fold 0)";               bash "$P/2_training/run_phase1.sh"
             stage "stage 2: training (post hoc runs, then default-model folds 1-4)"; bash "$P/2_training/run_posthoc_and_folds.sh"
             stage "stage 2: training (post hoc controls)";                          bash "$P/2_training/run_posthoc_controls.sh"; }
evaluate() { stage "stage 3: evaluation"; bash "$P/3_evaluation/run_evaluation.sh"; }
analysis() { stage "stage 4: tables and figures"
             if [ "$DRY_RUN" = 1 ]; then echo "  would run: bash pipeline/4_analysis/run_all.sh"; else bash "$P/4_analysis/run_all.sh"; fi; }
tests()    { stage "unit tests"; ( cd "$ROOT" && python -m pytest ); }   # settings in pyproject.toml

case "${1:-}" in
  data) data ;; train) train ;; evaluate) evaluate ;; analysis|paper) analysis ;; test) tests ;;
  all) data; train; evaluate; analysis ;;
  *) sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
