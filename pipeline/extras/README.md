# extras/

Scripts that no stage of `./reproduce.sh` runs. They were used once during the study, and each
left a result in the repository. They are kept so that those results can be traced to their code.

| File | What it did | What it left |
|---|---|---|
| `eval_budget_ladder.py` | compared 250, 500 and 1,000 training epochs of the default model before Phase 1 | `results/tables/epoch_length/` (Supplementary Table S2) |
| `eval_phase1_screen.py` | the first Phase 1 screening rule (metrics at threshold 0.5), superseded by the FROC rule (see "Protocol in brief" in the top-level README) | nothing that the paper reports |
| `eval_stats.py` | paired tests, bootstrap and Wilson intervals used by the two scripts above | - |
| `measure_batch_composition.py` | counted lesion-free batches under the default sampler | `results/tables/sampler_batch_composition.json` |
| `power_sim.py`, `power_worker.py` | the functions behind the Phase 2 power simulation | `results/tables/power/phase2_power_grid.csv` |
| `qc_overlays.py` | drew image and label overlays for visual checks of the preprocessing | figures that were inspected, not kept |

`eval_budget_ladder.py` and `eval_phase1_screen.py` import `eval_internal.py` from
`../3_evaluation/`, and their decision rules are covered by `../tests/test_budget_ladder.py` and
`../tests/test_phase1_screen.py`. The three models of the epoch-length comparison are not in the
Hugging Face release, and the call that ran the power simulation over its grid was not kept, so
neither result can be regenerated from this repository.
