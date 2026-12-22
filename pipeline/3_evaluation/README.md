# Stage 3: evaluation

```bash
./reproduce.sh evaluate    # or: bash pipeline/3_evaluation/run_evaluation.sh
```

`run_evaluation.sh` runs, in order:

1. `eval_internal.py` on each Phase 1 arm's fold-0 validation predictions and on the promoted post hoc run (Table 4)
2. `eval_internal.py` on the default model's folds 1 to 4, then `4_analysis/pool_internal_folds.py` (Table 2)
3. `froc_phase1_fold0.py` and `froc_select.py`: the Phase 1 screening endpoint and selection rule (Supplementary Table S5a)
4. `2_training/escape_check.py` for every run, then the trainability table and the gradient curves (Fig. 4)
5. `nnUNetv2_predict`: the five fold models as an ensemble on IDEAS, test-time mirroring on, then `eval_external.py` (Table 3)
6. `froc_curves.py`: FROC curves of both cohorts (Fig. 3a)

All tables go to `results/tables/` (names in `results/README.md`).

| File | Role |
|---|---|
| `metrics_common.py` | connected components, overlap, distance metrics shared by all evaluators |
| `eval_internal.py` | per-subject metrics against lesion masks (Bonn) |
| `eval_external.py` | per-subject metrics against resection cavities (IDEAS), strict and with a 5 mm tolerance |
| `froc_sweep.py`, `froc_phase1_fold0.py`, `froc_select.py`, `froc_curves.py` | FROC sweeps and the screening rule |

The epoch-length comparison and the first screening rule are in `../extras/`.
