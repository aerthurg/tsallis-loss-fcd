#!/usr/bin/env bash
# Evaluation of every trained model, in the order it was run after training finished.
# Recovered from the run record (Claude Science cells C759, C718, C738, C794, C121 and the IDEAS
# inference job). Writes the per-subject tables in results/tables/ and the FROC source data.
#     bash pipeline/3_evaluation/run_evaluation.sh
# Needs the GPU environment (requirements.txt), the preprocessed data and all trained runs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
cd "$S3"
RES=$nnUNet_results/Dataset501_BonnFCD
BONN_LAB=$nnUNet_raw/Dataset501_BonnFCD/labelsTr
COH=$COHORT
SPLITS=$FROZEN/splits_final.json

# 1. Phase 1 arms on fold 0 (Table 4): nnU-Net's own validation predictions, threshold 0.5
i=0
for arm in nnUNetTrainer nnUNetTrainerTsallis_q10 nnUNetTrainerTsallis_q15 \
           nnUNetTrainerTsallis_q07 nnUNetTrainerTsallis_q05 nnUNetTrainerTsallis_q03; do
  L=$(echo default tsallis_q1.0 tsallis_q1.5 tsallis_q0.7 tsallis_q0.5 tsallis_q0.3 | cut -d' ' -f$((i+1))); i=$((i+1))
  python eval_internal.py --pred $RES/${arm}__nnUNetPlans__3d_fullres/fold_0/validation --labels $BONN_LAB \
      --cohort $COH/cohort_bonn.csv --splits $SPLITS --arm $arm --out $TABLES/phase1_fold0_${L}.csv
done
python eval_internal.py --pred $RES/nnUNetTrainerTsallisBal_q03__nnUNetPlans__3d_fullres/fold_0/validation \
    --labels $BONN_LAB --cohort $COH/cohort_bonn.csv --splits $SPLITS --arm nnUNetTrainerTsallisBal_q03 \
    --out $TABLES/posthoc_fold0_tsallis_q0.3_balanced.csv

# 2. default model, folds 1-4 (fold 0 is arm A), then pooled out of fold (Table 2)
for f in 1 2 3 4; do
  python eval_internal.py --pred $RES/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_$f/validation --labels $BONN_LAB \
      --cohort $COH/cohort_bonn.csv --splits $SPLITS --arm baseline_fold$f --out $TABLES/default_fold${f}.csv
done
python "$S4/pool_internal_folds.py" --root "$ROOT"

# 3. Phase 1 screening FROC on fold 0 and the selection rule (Supplementary Table S5a)
for arm in nnUNetTrainer nnUNetTrainerTsallis_q10 nnUNetTrainerTsallis_q15; do
  python froc_phase1_fold0.py --prob-dir $RES/${arm}__nnUNetPlans__3d_fullres/fold_0/validation --labels $BONN_LAB \
      --cohort $COH/cohort_bonn.csv --arm $arm --out $TABLES/froc/froc_raw_bonn_${arm}.csv
done
#    results/tables/froc/guards.json (detection at 0.5, best EMA pseudo-Dice and non-finite-loss check per arm)
#    was written from the arm files and training logs before this step; it is kept in the repository.
python froc_select.py --raw $(for a in nnUNetTrainer nnUNetTrainerTsallis_q10 nnUNetTrainerTsallis_q15; do echo $TABLES/froc/froc_raw_bonn_$a.csv; done) --guards $TABLES/froc/guards.json \
    --out-prefix $TABLES/froc/phase1_froc

# 4. trainability of every run (Fig. 4b, Supplementary Table S3)
# The training drivers already wrote one file per post hoc run; the Phase 1 arms and the promoted run are added here.
for T in nnUNetTrainer nnUNetTrainerTsallis_q10 nnUNetTrainerTsallis_q15 nnUNetTrainerTsallis_q07 \
         nnUNetTrainerTsallis_q05 nnUNetTrainerTsallis_q03 nnUNetTrainerTsallisBal_q03; do
  [ -f $TABLES/trainability/${T}_escape.json ] || python "$S2/escape_check.py" --trainer $T --fold 0 --out $TABLES/trainability/${T}_escape.json
done
python "$S4/trainability_table.py" --root "$ROOT"
python "$S4/gradient_curves.py" --root "$ROOT"    # Fig. 4c

# 5. external test: five-fold ensemble on IDEAS, test-time mirroring on, probabilities saved
nnUNetv2_predict -i $nnUNet_raw/Dataset502_IDEAS/imagesTr -o $PRED_IDEAS \
    -d 501 -c 3d_fullres -tr nnUNetTrainer -f 0 1 2 3 4 -p nnUNetPlans --save_probabilities -npp 4 -nps 4 \
    > $LOGS/evaluation/predict_ideas.log 2>&1
python eval_external.py --pred $PRED_IDEAS --labels $nnUNet_raw/Dataset502_IDEAS/labelsTr \
    --cohort $COH/cohort_ideas.csv --prob-dir $PRED_IDEAS --arm baseline5f --tol-mm 5.0 \
    --out $TABLES/ideas_external.csv                                      # Table 3

# 6. FROC curves of both cohorts (Fig. 3a); the *_points.csv files are the figure's source data
python froc_curves.py --dataset ideas --prob-dirs $PRED_IDEAS \
    --labels $nnUNet_raw/Dataset502_IDEAS/labelsTr --cohort $COH/cohort_ideas.csv \
    --arm baseline5f --jobs 6 --out-prefix $TABLES/froc/froc_ideas_baseline5f
python froc_curves.py --dataset bonn --prob-dirs $(for f in 0 1 2 3 4; do echo $RES/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_$f/validation; done) \
    --labels $BONN_LAB --cohort $COH/cohort_bonn.csv \
    --arm baseline5f --jobs 6 --out-prefix $TABLES/froc/froc_bonn_baseline5f_oof
[ "$DRY_RUN" = 1 ] && { echo "dry run complete (evaluation)"; exit 0; }
cp $TABLES/froc/froc_bonn_baseline5f_oof_points.csv $RESULTS/source_data/froc_points_bonn_out_of_fold.csv
cp $TABLES/froc/froc_ideas_baseline5f_points.csv    $RESULTS/source_data/froc_points_ideas_external.csv
echo "evaluation complete; continue with stage 4: ./reproduce.sh analysis"
