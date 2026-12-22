# tests/

Run with `./reproduce.sh test` (or `python -m pytest` from the repository root; settings are in
`pyproject.toml`). A test whose requirements are absent is skipped with the reason.

| Test | Covers | Needs |
|---|---|---|
| `test_eval_modules.py` | internal and external metrics on synthetic volumes with known answers | nothing |
| `test_budget_ladder.py`, `test_phase1_screen.py` | the decision rules in `extras/` | nothing |
| `test_froc_real.py`, `test_external_real.py` | the FROC sweep and the external evaluation on the real image grids | the preprocessed labels in `nnunet/raw/` (after stage 1) |
| `test_tsallis_loss.py` | the Tsallis loss: closed forms, limits, gradients, numerical stability | PyTorch; one group also needs nnU-Net |
| `test_masked_dice.py` | the masked Dice loss against nnU-Net's own | PyTorch and nnU-Net with the trainers installed (stage 1 does this) |

`conftest.py` makes the stage folders importable and provides the data paths. Stage 1 runs
`test_tsallis_loss.py` and `test_eval_modules.py` before any training.
