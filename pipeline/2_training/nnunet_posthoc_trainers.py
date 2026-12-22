#!/usr/bin/env python
"""Post hoc trainers: q=0.7 seed repeats and the balanced-sampler rescue ladder.

DECLARED POST HOC. Not part of the pre-registered Phase 1 design. These test the
1/(1-q) bound as an EXPLANATION for the Phase 1 collapses and are reported as mechanism
tests, never as an intervention arm of the primary study.

PROBE BUDGET: 200 epochs, not 50. Phase 1 arm F (q=0.3) invalidated the 50-epoch gate with
its own data -- it escaped zero at epoch 4, trained to pseudo-Dice 0.53 with best EMA 0.4422,
and then collapsed abruptly at epoch 95 and never recovered over the following 500+ epochs.
A 50-epoch probe would have scored that arm as escaped. 200 epochs clears the only observed
late-collapse epoch by a wide margin; it cannot exclude a collapse later still, which is
stated as a limitation rather than designed away.

Two additions, both built on the existing Phase 1 trainers so that everything except the one
named modification is inherited unchanged:

1. Seeded q=0.7 repeats. nnU-Net v2 seeds nothing -- there is no manual_seed anywhere in
   nnUNetTrainer or run_training -- so repeated runs already differ. Seeding explicitly makes
   the repeats reproducible as well as independent and records which seed produced which
   trajectory. A fixed seed does NOT make a run bitwise deterministic here: run_training
   leaves cudnn.benchmark = True and several cuDNN kernels use non-deterministic atomics.
   That is deliberate -- forcing determinism would change the arithmetic relative to every
   Phase 1 arm. The seed fixes initialisation and sampling order, not reduction order.

2. Balanced-sampler rescue ladder at q = 0.7, 0.5 and 0.3. The sampler is the ONLY
   modification; ForegroundMaskedSoftDiceLoss is deliberately not enabled, so the loss
   composition is untouched and the "only the CE term differs" design is preserved.

3. Confirmation-tier seed repeats at q = 0.5 (seeds 201-203) and q = 0.3 (seeds 301-303),
   stock sampling, seed the only variable. TWO-TIER DESIGN, deliberately unequal:
     q = 0.7  deep replication, n = 6 -- allocated there because this condition
              contradicted ITSELF in our own prior runs (it escaped at epoch 6 in a
              50-epoch probe yet never escaped across 1000 epochs in Phase 1 arm D);
     q = 0.5, q = 0.3  confirmation, n = 3 each -- these behaved consistently in Phase 1
              and are replicated only to rule out a seed-specific accident, i.e. to be
              able to say "collapse in 3 of 3" rather than "in the one run we did".
   The depth allocation follows from the prior inconsistency, not from the results it
   explains. No cross-q escape-rate comparison is made or implied: at n = 6 versus n = 3 a
   Fisher exact test needs near-total separation to reach significance, so that claim is
   not reachable at any affordable run count and is dropped rather than pursued. Every run
   is reported, including the q = 0.7 runs that make the groups unequal -- discarding runs
   to balance the table would be selective reporting and a worse objection than uneven n.
   Seed ranges are kept distinct (101-105, 201-203, 301-303) so no run can be misattributed.
"""
import random

import numpy as np
import torch

__all__ = []

try:
    from nnunetv2.training.nnUNetTrainer.variants.nnunet_tsallis_loss import (
        nnUNetTrainerTsallis_q03,
        nnUNetTrainerTsallis_q05,
        nnUNetTrainerTsallis_q07,
    )
    from nnunetv2.training.nnUNetTrainer.variants.nnunet_balanced_sampler import (
        BalancedBatchMixin,
    )

    PROBE_EPOCHS = 200

    def _with_epochs(name, base, epochs):
        """Epoch-budget subclass. num_epochs must also be reset in on_train_start because
        nnUNetTrainer.__init__ assigns it as an INSTANCE attribute, shadowing the class one."""
        def on_train_start(self, _e=epochs, _b=base):
            self.num_epochs = _e
            return _b.on_train_start(self)
        return type(name, (base,), {"num_epochs": epochs, "on_train_start": on_train_start})

    class SeedMixin:
        """Seed Python, NumPy and torch before weight init and before sampling starts.

        Placed first in the MRO so it runs ahead of the trainer's own hooks.
        """

        seed: int = 0

        def _seed_everything(self, tag: str) -> None:
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
            self.print_to_log_file(
                f"[SeedMixin] seed={self.seed} applied at {tag}; cudnn.benchmark left "
                f"unchanged, so the run is seeded but not bitwise deterministic"
            )

        def initialize(self):
            self._seed_everything("initialize (weight init)")
            return super().initialize()

        def on_train_start(self):
            self._seed_everything("on_train_start (sampling order)")
            return super().on_train_start()

    # 200-epoch bases
    _q07_200 = _with_epochs("nnUNetTrainerTsallis_q07_200", nnUNetTrainerTsallis_q07, PROBE_EPOCHS)
    _q05_200 = _with_epochs("nnUNetTrainerTsallis_q05_200", nnUNetTrainerTsallis_q05, PROBE_EPOCHS)
    _q03_200 = _with_epochs("nnUNetTrainerTsallis_q03_200", nnUNetTrainerTsallis_q03, PROBE_EPOCHS)
    for _o in (_q07_200, _q05_200, _q03_200):
        globals()[_o.__name__] = _o
        __all__.append(_o.__name__)

    # Experiment 1: q = 0.7 seed repeats. Read-out is the SUSTAINED escape rate.
    SEEDS = (101, 102, 103, 104, 105)
    for _s in SEEDS:
        _n = f"nnUNetTrainerTsallis_q07_200_s{_s}"
        globals()[_n] = type(_n, (SeedMixin, _q07_200), {"seed": int(_s)})
        __all__.append(_n)

    # Experiment 2: balanced-sampler rescue ladder, every q that collapsed under stock sampling.
    for _n, _b in (("nnUNetTrainerTsallisBal_q07_200", _q07_200),
                   ("nnUNetTrainerTsallisBal_q05_200", _q05_200),
                   ("nnUNetTrainerTsallisBal_q03_200", _q03_200)):
        globals()[_n] = type(_n, (BalancedBatchMixin, _b), {})
        __all__.append(_n)

    # Tier 1 remediation (DECLARED POST HOC ROBUSTNESS CHECKS, approved 2026-12-07).
    # Matched-budget comparators. Every post hoc number in this study is a 200-epoch probe
    # whose only reference was a 1000-epoch model; these two supply the matched reference.
    #   nnUNetTrainer_200epochs     - stock Dice+CE baseline at the probe budget. nnU-Net
    #                                 ships only _1epoch/_250epochs/_500epochs etc., so the
    #                                 200-epoch variant does not exist and is built here.
    #   nnUNetTrainerBal_200epochs  - the balanced sampler applied to the STOCK baseline.
    #                                 This is the control that excludes the alternative
    #                                 explanation that the sampler simply improves every
    #                                 arm rather than specifically rescuing low q.
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as _StockTrainer

    nnUNetTrainer_200epochs = _with_epochs(
        "nnUNetTrainer_200epochs", _StockTrainer, PROBE_EPOCHS)
    nnUNetTrainerBal_200epochs = type(
        "nnUNetTrainerBal_200epochs", (BalancedBatchMixin, nnUNetTrainer_200epochs), {})
    __all__ += ["nnUNetTrainer_200epochs", "nnUNetTrainerBal_200epochs"]

    # Experiment 3: confirmation tier. Stock sampling, 200 epochs, seed the only variable.
    CONFIRM_SEEDS = {"q05": (_q05_200, (201, 202, 203)),
                     "q03": (_q03_200, (301, 302, 303))}
    for _tag, (_base, _seeds) in CONFIRM_SEEDS.items():
        for _s in _seeds:
            _n = f"nnUNetTrainerTsallis_{_tag}_200_s{_s}"
            globals()[_n] = type(_n, (SeedMixin, _base), {"seed": int(_s)})
            __all__.append(_n)

except ImportError:          # nnunetv2 absent (local dev / unit testing)
    SeedMixin = None         # type: ignore[assignment]
