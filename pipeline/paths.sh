# Shared locations for every shell script in pipeline/. Source it; do not run it.
# All paths derive from the repository root, so the repository can live anywhere.
# Any variable already set in the environment wins, e.g. to keep nnU-Net's
# preprocessed data on a fast disk:   export nnUNet_preprocessed=/scratch/pre
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PIPE=$ROOT/pipeline
S1=$PIPE/1_data; S2=$PIPE/2_training; S3=$PIPE/3_evaluation; S4=$PIPE/4_analysis; TESTS=$PIPE/tests
FROZEN=$ROOT/config/frozen; COHORT=$ROOT/config/cohort; MANIFEST=$ROOT/config/manifest
DRY_RUN=${DRY_RUN:-0}
if [ "$DRY_RUN" = 1 ]; then
  # Dry run: print every command that would run, train nothing, write only to a scratch folder.
  RESULTS=${RESULTS:-$(mktemp -d)}
  set +e; set +o pipefail
  exec 9>&2                                  # survives the log redirections in the drivers
  _dry() { echo "  would run: $*" >&9; }
  python() { if [ "${1:-}" = "-" ]; then cat >/dev/null; else _dry python "$@"; fi; }
  for _c in nnUNetv2_train nnUNetv2_predict nnUNetv2_preprocess nnUNetv2_extract_fingerprint aws pip nvidia-smi pdflatex latexmk; do
    eval "$_c() { _dry $_c \"\$@\"; }"
  done
fi
RESULTS=${RESULTS:-$ROOT/results}
TABLES=$RESULTS/tables     # per-subject and derived tables (the numbers behind the paper)
RUNS=$RESULTS/runs         # per run: nnU-Net training log, progress.png, validation summary
LOGS=$RESULTS/logs         # raw logs
export FCD_SRC=${FCD_SRC:-$ROOT/data/source}
export nnUNet_raw=${nnUNet_raw:-$ROOT/nnunet/raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$ROOT/nnunet/pre}
export nnUNet_results=${nnUNet_results:-$ROOT/nnunet/res}
PRED_IDEAS=${PRED_IDEAS:-$ROOT/nnunet/pred_ideas_baseline5f}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TABLES"/{froc,trainability,qc} "$RESULTS"/{source_data,supplementary_tables} "$RUNS" "$LOGS"/{preprocessing,training,drivers,evaluation}
