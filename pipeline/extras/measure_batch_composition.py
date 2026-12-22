#!/usr/bin/env python
"""Measure, by sampling the real dataloader, how often a training batch has no foreground.

Runs the stock `nnUNetDataLoader` and the study's `BalancedBatchDataLoader` through the
identical code path on the identical fold, so the before/after comparison cannot be an
artefact of two different measurement scripts.

Reports per loader:
  * fraction of batches with zero foreground voxels (the degenerate soft-Dice reward),
  * fraction of empty crops per batch slot, which exposes the silent fallback in
    `get_bbox` when a forced-foreground slot draws a case that has no foreground,
  * the share of slots filled by lesion-free cases, which is the healthy-control
    exposure that clinical specificity depends on.

Augmentation is disabled (`transforms=None`): this measures case selection and cropping,
which is what the sampler changes. Writes JSON to --out.
"""
import argparse
import json
import os
import tempfile

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json


def build(fold: int, dataset_name: str, configuration: str, plans_name: str):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    pre = os.environ["nnUNet_preprocessed"]
    plans = load_json(join(pre, dataset_name, plans_name + ".json"))
    # nnUNetTrainer.__init__ pops this key; the CLI runner injects it, we are not the CLI.
    plans.setdefault("continue_training", False)
    dj = load_json(join(pre, dataset_name, "dataset.json"))
    tr = nnUNetTrainer(plans, configuration, fold, dj, device=torch.device("cpu"))
    # Normally called from initialize(); it derives batch_size and the oversample
    # fraction exactly as a real run would, without building the network.
    tr._set_batch_size_and_oversample()
    ds_tr, _ = tr.get_tr_and_val_datasets()
    return tr, ds_tr


def run(loader, n_batches: int, bg_pool):
    empty_batch = 0
    slot_empty = None
    fg_per_batch = []
    hc_slots = 0
    total_slots = 0

    bg = set(bg_pool)

    for _ in range(n_batches):
        batch = loader.generate_train_batch()
        seg = batch["target"]
        if isinstance(seg, list):
            seg = seg[0]
        seg = np.asarray(seg)
        per_slot = [(seg[j] == 1).sum() for j in range(seg.shape[0])]
        if slot_empty is None:
            slot_empty = [0] * len(per_slot)
        for j, c in enumerate(per_slot):
            if c == 0:
                slot_empty[j] += 1
        tot = int(sum(int(c) for c in per_slot))
        fg_per_batch.append(tot)
        if tot == 0:
            empty_batch += 1
        for k in batch["keys"]:
            total_slots += 1
            if k in bg:
                hc_slots += 1

    fg_per_batch = np.array(fg_per_batch)
    return {
        "n_batches": n_batches,
        "empty_batches": empty_batch,
        "empty_batch_frac": empty_batch / n_batches,
        "slot_empty_counts": slot_empty,
        "slot_empty_frac": [s / n_batches for s in slot_empty],
        "fg_voxels_median": float(np.median(fg_per_batch)),
        "fg_voxels_mean": float(fg_per_batch.mean()),
        "fg_voxels_max": int(fg_per_batch.max()),
        "lesion_free_slot_share": hc_slots / total_slots,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Dataset501_BonnFCD")
    ap.add_argument("--configuration", default="3d_fullres")
    ap.add_argument("--plans", default="nnUNetPlans")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Keep the throwaway trainer's log out of the real results tree.
    os.environ["nnUNet_results"] = tempfile.mkdtemp(prefix="measure_results_")

    from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
    from nnunetv2.training.nnUNetTrainer.variants.nnunet_balanced_sampler import (
        BalancedBatchDataLoader,
        partition_by_foreground,
    )

    tr, ds_tr = build(args.fold, args.dataset, args.configuration, args.plans)
    patch = tr.configuration_manager.patch_size
    fg_pool, bg_pool = partition_by_foreground(ds_tr.source_folder, list(ds_tr.identifiers))

    out = {
        "fold": args.fold,
        "batch_size": tr.batch_size,
        "oversample_foreground_percent": tr.oversample_foreground_percent,
        "probabilistic_oversampling": tr.probabilistic_oversampling,
        "n_cases": len(ds_tr.identifiers),
        "n_foreground_bearing": len(fg_pool),
        "n_foreground_free": len(bg_pool),
        "loaders": {},
    }

    for name, cls in (("stock", nnUNetDataLoader), ("balanced", BalancedBatchDataLoader)):
        np.random.seed(args.seed)
        dl = cls(
            ds_tr,
            tr.batch_size,
            patch,
            patch,
            tr.label_manager,
            oversample_foreground_percent=tr.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=None,
            probabilistic_oversampling=tr.probabilistic_oversampling,
        )
        out["loaders"][name] = run(dl, args.n, bg_pool)
        print(name, json.dumps(out["loaders"][name], indent=2), flush=True)

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)

    bal = out["loaders"]["balanced"]
    if bal["empty_batches"] != 0:
        raise SystemExit(
            f"GUARANTEE VIOLATED: balanced loader produced {bal['empty_batches']} "
            f"foreground-free batches out of {bal['n_batches']}"
        )
    print("GUARANTEE HOLDS: 0 foreground-free batches under the balanced sampler")


if __name__ == "__main__":
    main()
