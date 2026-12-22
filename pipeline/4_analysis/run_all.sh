#!/usr/bin/env bash
# Stage 4: rebuild the derived tables, the supplementary tables and the figures from the per-subject results.
# Run from anywhere:  bash pipeline/4_analysis/run_all.sh     (or ./reproduce.sh analysis)
# Steps whose inputs are absent are skipped with a message (see README.md for what each needs).
set -euo pipefail
cd "$(dirname "$0")/../.."
A=pipeline/4_analysis
have() { [ -e "$1" ]; }
skip() { echo "SKIP  $1  (missing: $2)"; }
RES=nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres

# 1. derived tables (no images needed)
if have $RES/fold_4/validation/summary.json; then python $A/pool_internal_folds.py
else skip pool_internal_folds.py "$RES (download from Hugging Face)"; fi
python $A/trainability_table.py
python $A/training_curves.py

# 2. supplementary tables S1 to S7 (results/supplementary_tables/)
python $A/supplementary_tables.py
if have data/source/BONN_DATASET; then python $A/extract_acquisition.py
else skip extract_acquisition.py "data/source (OpenNeuro download); the stored results/source_data/acquisition_per_scan.csv is used"; fi
python $A/supplementary_tables_s4c_s6_s7.py

# 3. figures (the example-case panels need the preprocessed images and the predictions)
if have nnunet/raw/Dataset501_BonnFCD && have nnunet/pred_ideas_baseline5f; then python $A/make_figures.py
else skip make_figures.py "nnunet/raw and nnunet/pred_ideas_baseline5f"; fi

# 4. manuscript and Supplementary Information (only where the manuscript sources are present)
if have paper/sn-article.tex; then
  python paper/supplementary/make_supplementary_information.py
  ( cd paper/supplementary && pdflatex -interaction=nonstopmode supplementary-information.tex >/dev/null \
                           && pdflatex -interaction=nonstopmode supplementary-information.tex >/dev/null )
  ( cd paper && latexmk -pdf -interaction=nonstopmode sn-article.tex >/dev/null && python build_submission.py )
  echo "done: tables in results/, figures in paper/figures/, PDFs in paper/"
else
  skip "manuscript and supplement PDFs" "paper/ (the manuscript sources will be added to the repository on publication)"
  echo "done: tables in results/tables/ and results/supplementary_tables/"
fi
