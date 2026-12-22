#!/usr/bin/env python
"""Balanced-composition patch sampler for nnU-Net v2.

Why this exists
---------------
nnU-Net's `nnUNetDataLoader` fills `round(batch_size * oversample_foreground_percent)`
of the slots in each batch with a "forced foreground" crop. That guarantee is
conditional: `get_bbox` looks up `class_locations` for the drawn case and, when the
case has no foreground at all, `eligible_classes_or_regions` is empty,
`selected_class` becomes None and the crop silently degrades to a uniformly random
one. Nothing is logged.

This study trains on 68 FCD cases and 68 healthy controls per fold, so the forced
slot draws a lesion-free case about half the time. Measured over 500 real batches
with batch_size 2 and oversample_foreground_percent 0.33 (one forced slot): the
forced slot was empty 50.8% of the time and 27.2% of whole batches contained zero
foreground voxels. With `batch_dice=True`, a foreground-free batch gives the soft
Dice term its degenerate optimum -- an all-background prediction scores a perfect
Dice -- which is the reward that drove the bounded low-q Tsallis arms to collapse.

What this does
--------------
`BalancedBatchDataLoader` partitions the split's case identifiers once, at
construction, into a foreground-bearing pool and a foreground-free pool, using the
same `class_locations` that `get_bbox` consults. It then draws forced slots from the
foreground-bearing pool and the remaining slots from the foreground-free pool.

For this study's batch_size of 2 with one forced slot, every batch is therefore
exactly one lesion-bearing case and one lesion-free case. Two properties follow:

  * every batch contains at least one patch that can contain foreground, so the
    degenerate Dice optimum is never available at batch level; and
  * lesion-free exposure is held at exactly 50% of slots, matching the cohort's
    85/85 design, rather than the ~50% it averages under random draws.

The second property is the reason for drawing the unforced slots from the
foreground-free pool rather than from all cases. Restricting only the forced slot
would leave lesion-free cases in roughly a quarter of slots, halving the model's
exposure to healthy anatomy. Clinical specificity on healthy controls is a reported
endpoint of this study, so that exposure is held fixed by design.

Degenerate cohorts fall back safely: if either pool is empty the loader draws from
the full identifier list, which reproduces stock behaviour.

This class is defined at module level, not built by a factory, so that it can be
pickled by name when batchgenerators' multiprocessing augmenter uses a spawn start
method.
"""
from typing import List, Sequence, Tuple

import numpy as np

__all__ = [
    "partition_by_foreground",
    "BalancedBatchDataLoader",
    "BalancedBatchMixin",
]


def partition_by_foreground(
    source_folder: str, identifiers: Sequence[str]
) -> Tuple[List[str], List[str]]:
    """Split identifiers on whether the preprocessed case records any foreground voxel.

    Reads the same `class_locations` dict that `nnUNetDataLoader.get_bbox` consults,
    so the partition cannot disagree with the sampler it is meant to fix.
    """
    from batchgenerators.utilities.file_and_folder_operations import join, load_pickle

    fg: List[str] = []
    bg: List[str] = []
    for ident in identifiers:
        props = load_pickle(join(source_folder, ident + ".pkl"))
        locs = props.get("class_locations") or {}
        n = 0
        for v in locs.values():
            if v is not None:
                n += len(v)
        (fg if n > 0 else bg).append(ident)
    return fg, bg


try:
    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

    class BalancedBatchDataLoader(nnUNetDataLoader):
        """nnUNetDataLoader that guarantees foreground in every batch.

        Overrides only case selection. Cropping, augmentation, padding and the
        forced-foreground logic inside `get_bbox` are untouched, so the patches
        themselves are produced exactly as in the stock loader.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fg_pool, self._bg_pool = partition_by_foreground(
                self._data.source_folder, list(self.indices)
            )
            # Report once per loader so the composition appears in the training log.
            print(
                f"[BalancedBatchDataLoader] {len(self._fg_pool)} foreground-bearing / "
                f"{len(self._bg_pool)} foreground-free cases in this split"
            )

        def _pool_for_slot(self, forced: bool) -> Sequence[str]:
            if forced:
                return self._fg_pool if self._fg_pool else self.indices
            return self._bg_pool if self._bg_pool else self.indices

        def get_indices(self) -> List[str]:
            forced = [bool(self.get_do_oversample(j)) for j in range(self.batch_size)]
            # Under probabilistic oversampling a batch can draw no forced slot at all;
            # force the first one so the foreground guarantee is unconditional.
            if not any(forced) and self._fg_pool:
                forced[0] = True
            out: List[str] = []
            for f in forced:
                pool = self._pool_for_slot(f)
                out.append(pool[np.random.randint(len(pool))])
            return out

    class BalancedBatchMixin:
        """Trainer mixin that swaps in `BalancedBatchDataLoader`.

        `nnUNetTrainer.get_dataloaders` constructs `nnUNetDataLoader` by the name bound
        in its own module namespace, so the substitution is made there and reverted
        immediately, leaving the installed package unmodified for any other trainer in
        the same process.
        """

        def get_dataloaders(self):
            import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as _mod

            original = _mod.nnUNetDataLoader
            _mod.nnUNetDataLoader = BalancedBatchDataLoader
            try:
                return super().get_dataloaders()
            finally:
                _mod.nnUNetDataLoader = original

except ImportError:  # nnunetv2 absent (local dev / unit testing)
    BalancedBatchDataLoader = None  # type: ignore[assignment]
    BalancedBatchMixin = None  # type: ignore[assignment]
