# Stage 4: analysis

```bash
./reproduce.sh analysis    # or: bash pipeline/4_analysis/run_all.sh
```

Turns the per-subject evaluation tables into the derived tables, the supplementary tables and the
figures. No GPU is needed. Every script takes `--root` (repository root) and `--out` (output
folder; by default the file's usual place in the repository), and `run_all.sh` skips any step whose
inputs are missing and says why.

| Script | Writes | Needs |
|---|---|---|
| `pool_internal_folds.py` | `results/tables/default_by_fold.csv`, `default_out_of_fold.csv` (Table 2) | the per-fold tables in `results/tables/` and the five `validation/summary.json` of the default model (Hugging Face) |
| `trainability_table.py` | `results/tables/trainability_table.csv` | `results/tables/trainability/*_escape.json` |
| `training_curves.py` | `results/source_data/training_curves_all_runs.csv` (Fig. 4a,b) | `results/runs/*/training_log_*.txt` |
| `supplementary_tables.py` | `results/supplementary_tables/table_S1` to `table_S5b` | `config/frozen/`, `results/tables/`, `results/runs/*/summary.json` |
| `extract_acquisition.py` | `results/source_data/acquisition_per_scan.csv` | the source images in `data/source/` |
| `supplementary_tables_s4c_s6_s7.py` | `results/supplementary_tables/table_S4c`, `S6`, `S7` | `results/tables/`, `config/cohort/`, `results/source_data/acquisition_per_scan.csv` |
| `make_figures.py` | Figs 1 to 4, in `paper/figures/` | `results/`, plus the preprocessed images and predictions for the MRI panels |
| `gradient_curves.py` | `results/tables/gradient_curves.csv` (Fig. 4c) | PyTorch and nnU-Net with the trainers installed |

## What a rerun reproduces exactly, and what it does not

Regenerated from the stored results, Table 2, the training curves and Supplementary Tables S1, S2,
S3, S4a, S5a, S6 and S7 are identical to the stored files. Four things differ:

- **`trainability_table.csv`** now lists 26 runs; the stored version has the 21 that existed when it
  was made. The 21 are identical.
- **Bootstrap intervals in S4b and S5b** depend on the random seed. Every count, proportion, Wilson
  interval, Wilcoxon statistic and P value is identical; with `--seed 0` these intervals differ:

  | Table | Row | Stored | Regenerated |
  |---|---|---|---|
  | S4b | median DSC, radiological suspicion | 0.302 to 0.600 | 0.306 to 0.597 |
  | S5b | precision, q = 1.0 | −0.047 to 0.000 | −0.047 to −0.003 |
  | S5b | precision, q = 1.5 | −0.007 to 0.002 | −0.020 to 0.002 |
  | S5b | recall, q = 1.5 | −0.010 to 0.010 | −0.046 to 0.010 |

  The S5b intervals are bootstraps of a median over 14 to 15 paired differences, most of them zero,
  so they are unstable from seed to seed. No P value or conclusion depends on them.
- **Lesion-volume tertiles in S4c** have boundaries that fall on patients' exact values (1,674 and
  2,815 mm³). Depending on the NumPy version, floating-point rounding can put each of those two
  patients on either side of its boundary, which changes the tertile rows by one patient.
- **`power/phase2_power_grid.csv`** is not regenerated: the short interactive call that ran the
  simulation functions over the effect grid (10,000 replicates per setting) was not kept.

## What stage 3 produces

The per-subject tables in `results/tables/`, the Phase 1 screening files in `results/tables/froc/`
and the final FROC points in `results/source_data/` are written on the GPU machine by
`pipeline/3_evaluation/run_evaluation.sh`. `results/tables/epoch_length/` holds the epoch-length
comparison of the default model (250, 500 and 1,000 epochs, `batch_dice=False`) from before
Phase 1; those three models are not in the Hugging Face release.
`results/tables/sampler_batch_composition.json` is the count of lesion-free batches (130 of 500)
quoted in the Results.
