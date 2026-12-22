#!/usr/bin/env python
"""Soft Dice loss with the foreground-free unit masked out.

Why
---
nnU-Net's `MemoryEfficientSoftDiceLoss` is evaluated with `do_bg=False` and
`smooth=1e-5`. On a unit (a batch when `batch_dice=True`, otherwise a sample) whose
ground truth contains no foreground, `sum_gt` and `intersect` are both zero and

    dice = smooth / (sum_pred + smooth)

so an all-background prediction (`sum_pred -> 0`) scores dice = 1.0 and loss -1.0 --
a *perfect* score for predicting nothing. With 68 lesion-free controls among 136
training cases, 26.0% of real batches are foreground-free (measured, 500 batches),
and that reward is what pulled the bounded low-q Tsallis arms into an absorbing
all-background state.

This class zeroes the Dice contribution of any unit with no ground-truth foreground,
so such units are scored by the cross-entropy / Tsallis term alone. Units that do
contain foreground are scored exactly as upstream.

Reduction
---------
The surviving units are averaged over the *valid* units rather than over all units,
which keeps the Dice term's scale -- and hence the 1:1 Dice:CE weighting of
`DC_and_CE_loss` -- independent of how many units happen to be empty. When every unit
is empty the Dice term returns exactly 0 while keeping the autograd graph alive, so
the batch still produces gradients through the CE / Tsallis term.

With `batch_dice=True`, which this study uses, the unit is the whole batch: masking is
therefore keyed on whether the *batch* contains foreground. The per-sample case is
implemented identically and is exercised by the tests.

Provenance
----------
`forward` is a line-for-line copy of `MemoryEfficientSoftDiceLoss.forward` from
nnunetv2 2.8.1 up to and including the computation of `dc`; only the final reduction
differs. `test_masked_dice.py` asserts bit-identical agreement with upstream on
foreground-bearing inputs so that the copy cannot drift silently.
"""
import torch
from torch import nn

__all__ = ["ForegroundMaskedSoftDiceLoss"]

try:
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

    class ForegroundMaskedSoftDiceLoss(MemoryEfficientSoftDiceLoss):
        def forward(self, x, y, loss_mask=None):
            if self.apply_nonlin is not None:
                x = self.apply_nonlin(x)

            axes = tuple(range(2, x.ndim))

            with torch.no_grad():
                if x.ndim != y.ndim:
                    y = y.view((y.shape[0], 1, *y.shape[1:]))

                if x.shape == y.shape:
                    y_onehot = y.to(torch.float32)
                else:
                    y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.float32)
                    y_onehot.scatter_(1, y.long(), 1)

                if not self.do_bg:
                    y_onehot = y_onehot[:, 1:]

                sum_gt = (
                    y_onehot.sum(axes, dtype=torch.float32)
                    if loss_mask is None
                    else (y_onehot * loss_mask).sum(axes, dtype=torch.float32)
                )

            if not self.do_bg:
                x = x[:, 1:]

            if loss_mask is None:
                intersect = (x * y_onehot).sum(axes, dtype=torch.float32)
                sum_pred = x.sum(axes, dtype=torch.float32)
            else:
                intersect = (x * y_onehot * loss_mask).sum(axes, dtype=torch.float32)
                sum_pred = (x * loss_mask).sum(axes, dtype=torch.float32)

            if self.batch_dice:
                if self.ddp:
                    from nnunetv2.utilities.ddp_allgather import AllGatherGrad

                    intersect = AllGatherGrad.apply(intersect).sum(0, dtype=torch.float32)
                    sum_pred = AllGatherGrad.apply(sum_pred).sum(0, dtype=torch.float32)
                    sum_gt = AllGatherGrad.apply(sum_gt).sum(0, dtype=torch.float32)

                intersect = intersect.sum(0, dtype=torch.float32)
                sum_pred = sum_pred.sum(0, dtype=torch.float32)
                sum_gt = sum_gt.sum(0, dtype=torch.float32)

            dc = (2 * intersect + self.smooth) / (
                sum_gt + sum_pred + float(self.smooth)
            ).clamp_min(1e-8)

            # ---- the only departure from upstream -------------------------------
            # `clamp_min(1)` avoids a division by zero and, with no `.item()` call,
            # avoids a host-device synchronisation on every loss evaluation. When no
            # unit is valid the numerator is exactly 0, so the Dice term contributes
            # zero value and zero gradient while the graph stays alive for the
            # CE / Tsallis term.
            valid = (sum_gt > 0).to(dc.dtype)
            dc = (dc * valid).sum() / valid.sum().clamp_min(1.0)
            # ---------------------------------------------------------------------

            return -dc

except ImportError:  # nnunetv2 absent (local dev / unit testing)
    ForegroundMaskedSoftDiceLoss = None  # type: ignore[assignment]
