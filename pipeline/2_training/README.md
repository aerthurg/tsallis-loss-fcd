# Stage 2: training

```bash
./reproduce.sh train       # the three drivers below, in order
```

| Driver | Runs |
|---|---|
| `run_phase1.sh` | Phase 1: `nnUNetTrainer` (default Dice + cross-entropy) and Tsallis q = 1.0, 1.5, 0.7, 0.5, 0.3 on fold 0, 1,000 epochs each |
| `run_posthoc_and_folds.sh` | declared post hoc: five q = 0.7 seed repeats, the balanced-sampler runs (q = 0.7, 0.5, 0.3) and three seeded runs each at q = 0.5 and 0.3 (200 epochs); at most one balanced run promoted to 1,000 epochs by a fixed rule; then the default model on folds 1 to 4 |
| `run_posthoc_controls.sh` | declared post hoc controls: default model for 200 epochs with and without the balanced sampler (fold 0), and Tsallis q = 0.7, 0.5, 0.3 on fold 1 |

Every driver checks the GPU before each run, stops the chain if a run exits with an error, ends
implausibly fast or does not write all 34 validation predictions, skips a finished run, and copies
each finished run's training log and validation summary to `results/runs/`. Each driver first
checks that the previous one finished; `WAIT_FOR_PHASE1=1` and `WAIT_FOR_PHASE2=1` make it wait
instead (how the drivers were chained originally). The collapse watchdog only reports: every run
uses its full epoch budget.

| File | Role |
|---|---|
| `nnunet_tsallis_loss.py` | the Tsallis cross-entropy loss and its trainers |
| `nnunet_balanced_sampler.py` | the balanced patch sampler |
| `nnunet_posthoc_trainers.py` | the seeded, 200-epoch and fold-1 trainers of the post hoc runs |
| `nnunet_masked_dice.py` | a masked-Dice variant, implemented and tested but not used in any reported run; `nnunet_tsallis_loss.py` imports it, so it must be installed |
| `install_trainers.py` | copies the four files above into nnU-Net, which only finds trainers inside its own package (stage 1 runs it) |
| `provenance_gate.py` | checks, before any training, that the installed loss and split are the frozen ones |
| `collapse_watchdog.py`, `escape_check.py` | report whether a run produces foreground (the trainability results) |

One 1,000-epoch run takes 15 to 17 hours on an RTX 3090 (about 57 s per epoch); all 30 runs,
14,800 epochs, about 235 GPU-hours.
