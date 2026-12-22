# pipeline/

The code of the study, one folder per stage. Run stages through `./reproduce.sh` at the top of the
repository, or call a stage's script directly; both work from any folder.

| Stage | Folder | Entry script | Reads | Writes |
|---|---|---|---|---|
| 1 | `1_data/` | `prepare_data.sh` | OpenNeuro, the IDEAS masks, `config/` | `data/source/`, `nnunet/raw/`, `nnunet/pre/` |
| 2 | `2_training/` | `run_phase1.sh`, `run_posthoc_and_folds.sh`, `run_posthoc_controls.sh` | `nnunet/pre/` | `nnunet/res/`, `results/runs/`, `results/logs/` (not published) |
| 3 | `3_evaluation/` | `run_evaluation.sh` | `nnunet/res/`, `nnunet/raw/`, `config/` | `results/tables/`, `nnunet/pred_ideas_baseline5f/` |
| 4 | `4_analysis/` | `run_all.sh` | `results/tables/`, `results/runs/` | derived tables, `results/supplementary_tables/`, figures |
| - | `tests/` | `./reproduce.sh test` (pytest) | small synthetic volumes; two tests also read `nnunet/raw/` | nothing |
| - | `extras/` | none | - | scripts used once during the study that no stage runs (see its README) |

`paths.sh` is sourced by every shell script and defines all locations relative to the repository.
Set any of these before running a stage to use another place:

| Variable | Default | Holds |
|---|---|---|
| `FCD_SRC` | `data/source` | the OpenNeuro downloads and the IDEAS masks |
| `nnUNet_raw` | `nnunet/raw` | the preprocessed images in nnU-Net layout |
| `nnUNet_preprocessed` | `nnunet/pre` | nnU-Net's preprocessed arrays (a fast disk helps) |
| `nnUNet_results` | `nnunet/res` | trained runs and their validation predictions |
| `PRED_IDEAS` | `nnunet/pred_ideas_baseline5f` | the ensemble's predictions on IDEAS |
| `RESULTS` | `results` | tables, per-run summaries and logs |

`DRY_RUN=1` makes every stage print the commands it would run. Nothing is trained, and anything a
script would write goes to a scratch folder.

## Conventions

- Each stage folder holds one entry script (`.sh`) and the Python scripts it calls. Scripts in the
  same folder import each other directly; nothing is installed as a package.
- Functions used by more than one script live in one place: `3_evaluation/metrics_common.py`
  (components, overlap, distances), `3_evaluation/froc_sweep.py` (probability loading, FROC points)
  and `4_analysis/_common.py` (arguments, Wilson interval).
- The Python code of stages 1 and 2 is kept as it ran. Stages 3 and 4, the tests and `extras/` pass
  `ruff check` with the settings in `pyproject.toml`.

Some scripts were renamed after the runs, so the logs in `docs/provenance/` use the old names:

| Name in the logs | Name now |
|---|---|
| `run_phase1_full.sh` | `2_training/run_phase1.sh` |
| `run_posthoc_phase2.sh` | `2_training/run_posthoc_and_folds.sh` |
| `run_tier1.sh` | `2_training/run_posthoc_controls.sh` |
| `froc_run_bonn.py` | `3_evaluation/froc_phase1_fold0.py` |
| `froc_final.py` | `3_evaluation/froc_curves.py` |
| `make_added_tables.py` | `4_analysis/supplementary_tables_s4c_s6_s7.py` |

## Things that are fixed and must not be regenerated

| File | SHA-256 |
|---|---|
| `config/frozen/nnUNetPlans.json` | `cecbc189b49cdda3c81930c1ec798630a6099b8f836970efa8a08674fad80f05` |
| `config/frozen/splits_final.json` | `f20bf079d7626e9884c1a9eb8f915c3318c989b2f585a0c0be612bfdcc884ae4` |

`batch_dice` is `True` in the plan (the approved protocol amendment). `nnUNetv2_plan_experiment` is
never run. The four `nnunet_*.py` files in `2_training/` are byte-identical to the ones used for
training (MD5 in `docs/provenance/source_trainers.md5`); the trainer class names appear in the
folder names of the released weights, so they are not renamed.
