# results/

What the pipeline produced. Nothing here needs a GPU to read.

## tables/: the numbers behind the paper

One row per subject unless noted. Written by stage 3 (`pipeline/3_evaluation/`) and stage 4.

| File | Contents | Paper |
|---|---|---|
| `phase1_fold0_default.csv` | default loss, fold 0 (this is also fold 0 of the default model) | Tables 2, 4 |
| `phase1_fold0_tsallis_q{1.0,1.5,0.7,0.5,0.3}.csv` | the five Tsallis arms, fold 0 | Table 4 |
| `posthoc_fold0_tsallis_q0.3_balanced.csv` | the promoted post hoc run (q = 0.3, balanced sampler) | Table 4 |
| `default_fold{1..4}.csv` | default model, folds 1 to 4 | Table 2 |
| `default_out_of_fold.csv` | all 170 Bonn subjects, each scored by the model that did not see it | Table 2, Fig. 2 |
| `default_by_fold.csv` | one row per fold | Table 2 |
| `ideas_external.csv` | the 116 IDEAS subjects, five-model ensemble | Table 3, Fig. 3 |
| `trainability_table.csv`, `trainability/` | whether each run produced foreground; one JSON per run | Fig. 4b, Table S3 |
| `gradient_curves.csv` | loss gradient against predicted probability | Fig. 4c |
| `froc/` | Phase 1 screening FROC, bootstrap and the recorded decision | Table S5a |
| `epoch_length/` | 250, 500 and 1,000 epochs compared | Table S2 |
| `power/` | the power simulation grid | Methods |
| `sampler_batch_composition.json` | lesion-free batches under the default sampler | Results |
| `qc/` | per-scan preprocessing and brain-extraction checks | Methods |

## supplementary_tables/: the data of Supplementary Tables S1 to S7

One CSV per table, written by `pipeline/4_analysis/supplementary_tables.py` (S1 to S5) and
`supplementary_tables_s4c_s6_s7.py` (S4c, S6, S7). `added_statistics.json` holds a few extra numbers quoted in
the main text.

## source_data/: the data behind the figures

| File | Figure |
|---|---|
| `froc_points_bonn_out_of_fold.csv`, `froc_points_ideas_external.csv` | Fig. 3a |
| `training_curves_all_runs.csv` | Fig. 4a,b |
| `acquisition_per_scan.csv` | Supplementary Table S6 |

## runs/: one folder per training run

nnU-Net's training log and the validation `summary.json` of each of the 30 runs. The folder name is
the trainer class, with `_f<fold>` for runs outside Phase 1. The weights and the training-progress
plots are on Hugging Face.

The `arm` column inside the tables keeps the label given at evaluation time (for example
`baseline_fold1`, and `nnUNetTrainer_fold2` for fold 2).
