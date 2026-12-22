"""
Tsallis q-logarithm cross-entropy for nnU-Net v2.

    L_q(p) = -ln_q(p) = (1 - p^(1-q)) / (1 - q)      q != 1
    L_1(p) = -log(p)                                  q  = 1   (exact Shannon CE)

    dL/dp = -p^(-q)

Properties (see Stage 1 audit, section 2.1):
  * continuous in q; q -> 1 is the exact Shannon/extensive limit
  * bounded by 1/(1-q) for q < 1  -> damped gradient on low-confidence voxels (FP suppression)
  * q = 0 recovers MAE;  q > 1 amplifies the gradient on hard voxels
  * maps onto the GCE loss of Zhang & Sabuncu (2018) by q_GCE = 1 - q_Tsallis;
    q = 0.5 is the unique fixed point of that map.

Only the cross-entropy term of nnU-Net's compound loss is replaced. The soft Dice term,
architecture, patch size, batch size, optimiser, LR schedule, augmentation and the frozen
splits_final.json are untouched, so every arm differs in exactly one component.
"""
from typing import Optional
import torch
from torch import nn, Tensor


class TsallisCrossEntropyLoss(nn.Module):
    """Drop-in replacement for nnU-Net's RobustCrossEntropyLoss.

    Accepts logits of shape (B, C, *spatial) and targets of shape (B, 1, *spatial)
    or (B, *spatial), matching RobustCrossEntropyLoss semantics including ignore_index.
    """

    def __init__(self, q: float = 1.0, ignore_index: int = -100, eps: float = 1e-7):
        super().__init__()
        if q < 0:
            raise ValueError(
                f"q={q} < 0 is outside the admissible range: Tsallis (1988) shows the "
                "equiprobable state is a minimum, not a maximum, for q < 0, so S_q is not concave."
            )
        self.q, self.ignore_index, self.eps = float(q), ignore_index, float(eps)

    def extra_repr(self) -> str:
        return f"q={self.q}, ignore_index={self.ignore_index}, eps={self.eps}"

    def forward(self, inp: Tensor, target: Tensor) -> Tensor:
        # match RobustCrossEntropyLoss: drop a singleton channel axis on the target
        if target.ndim == inp.ndim and target.shape[1] == 1:
            target = target[:, 0]
        target = target.long()

        logp_all = torch.log_softmax(inp, dim=1)                      # (B, C, *spatial)

        valid = target != self.ignore_index
        # gather needs in-range indices everywhere; masked-out entries are discarded after
        safe = torch.where(valid, target, torch.zeros_like(target))
        logp = logp_all.gather(1, safe.unsqueeze(1)).squeeze(1)       # (B, *spatial)

        # The log-space clamp is an overflow guard for q > 1 ONLY, and must not be applied
        # otherwise. For q > 1, a = 1 - q < 0 and exp(a * logp) overflows once logp is
        # sufficiently negative (measured: +inf at logit scale 40 for q = 1.5), so the clamp
        # is required there. For q <= 1 the loss is finite and its gradient bounded even at
        # logit scale 100 (measured), and clamping is actively harmful: torch.clamp has ZERO
        # gradient outside its range, so confidently-wrong voxels -- precisely those carrying
        # the largest cross-entropy gradient -- would contribute none at all. At q = 1 that
        # silently replaces Shannon CE with a truncated surrogate and breaks the exact
        # extensive limit this study claims.
        if self.q > 1.0:
            logp = logp.clamp(min=float(torch.log(torch.tensor(self.eps))), max=0.0)

        if self.q == 1.0:
            loss = -logp                                              # exact Shannon CE
        else:
            a = 1.0 - self.q
            loss = (1.0 - torch.exp(a * logp)) / a                    # (1 - p^(1-q)) / (1-q)

        if valid.all():
            return loss.mean()
        n = valid.sum()
        if n == 0:
            return inp.sum() * 0.0                                    # keeps the graph alive
        return (loss * valid).sum() / n


def _dice_class(mask_empty_dice: bool):
    """Pick the soft-Dice implementation. See nnunet_masked_dice for why masking exists."""
    from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

    if not mask_empty_dice:
        return MemoryEfficientSoftDiceLoss
    from nnunetv2.training.nnUNetTrainer.variants.nnunet_masked_dice import (
        ForegroundMaskedSoftDiceLoss,
    )

    return ForegroundMaskedSoftDiceLoss


def build_dc_ce(configuration_manager, label_manager, is_ddp: bool,
                mask_empty_dice: bool = False):
    """nnU-Net v2 compound loss, optionally with the foreground-free unit masked out
    of the Dice term. The cross-entropy term is nnU-Net's own, untouched."""
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss

    return DC_and_CE_loss(
        {"batch_dice": configuration_manager.batch_dice, "smooth": 1e-5,
         "do_bg": False, "ddp": is_ddp},
        {}, weight_ce=1, weight_dice=1,
        ignore_label=label_manager.ignore_label,
        dice_class=_dice_class(mask_empty_dice),
    )


def build_tsallis_dc_ce(configuration_manager, label_manager, is_ddp: bool, q: float,
                        mask_empty_dice: bool = False):
    """nnU-Net v2 compound loss with the CE term replaced by Tsallis -ln_q."""
    loss = build_dc_ce(configuration_manager, label_manager, is_ddp, mask_empty_dice)
    # swap only the CE term; preserve nnU-Net's ignore_index convention
    ign = loss.ce.ignore_index if hasattr(loss.ce, "ignore_index") else -100
    loss.ce = TsallisCrossEntropyLoss(q=q, ignore_index=ign)
    return loss


# --------------------------------------------------------------------------------------
# Trainers. _build_loss mirrors nnUNetTrainer._build_loss, changing only the CE term.
# --------------------------------------------------------------------------------------
try:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    def _wrap_deep_supervision(trainer, loss):
        """Apply nnU-Net's deep-supervision weighting, unchanged from upstream."""
        import numpy as np
        from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

        if trainer._do_i_compile():
            loss.dc = torch.compile(loss.dc)
        if not trainer.enable_deep_supervision:
            return loss
        scales = trainer._get_deep_supervision_scales()
        weights = np.array([1 / (2 ** i) for i in range(len(scales))])
        weights[-1] = 0
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(loss, weights)

    class nnUNetTrainerMaskedDice(nnUNetTrainer):
        """Stock nnU-Net v2 loss (Dice + CE) with the foreground-free unit masked out
        of the Dice term. This is the study's baseline arm under protocol amendment 3;
        the cross-entropy term and everything else are nnU-Net's own."""

        def _build_loss(self):
            if self.label_manager.has_regions:
                raise NotImplementedError(
                    "Region-based training is not used in this study (single foreground label)."
                )
            loss = build_dc_ce(
                self.configuration_manager, self.label_manager, self.is_ddp,
                mask_empty_dice=True,
            )
            return _wrap_deep_supervision(self, loss)

    class nnUNetTrainerTsallis(nnUNetTrainer):
        """Base class. Subclasses set `q`; everything else is inherited unchanged."""
        q: float = 1.0
        mask_empty_dice: bool = False

        def _build_loss(self):
            import numpy as np
            from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

            if self.label_manager.has_regions:
                raise NotImplementedError(
                    "Region-based training is not used in this study (single foreground label)."
                )
            loss = build_tsallis_dc_ce(
                self.configuration_manager, self.label_manager, self.is_ddp, self.q,
                mask_empty_dice=self.mask_empty_dice,
            )
            if self._do_i_compile():
                loss.dc = torch.compile(loss.dc)

            if self.enable_deep_supervision:
                deep_supervision_scales = self._get_deep_supervision_scales()
                weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
                weights[-1] = 0
                weights = weights / weights.sum()
                loss = DeepSupervisionWrapper(loss, weights)
            return loss

    def _mk(name, q, epochs=None, mask_empty_dice=False):
        ns = {"q": float(q), "mask_empty_dice": bool(mask_empty_dice)}
        if epochs is not None:
            def on_train_start(self, _e=epochs):
                self.num_epochs = _e
                return nnUNetTrainerTsallis.on_train_start(self)
            ns["num_epochs"] = epochs
            ns["on_train_start"] = on_train_start
        return type(name, (nnUNetTrainerTsallis,), ns)

    # Phase 1 screening arms (Fold 0). Arm A is nnU-Net's stock trainer, not defined here.
    nnUNetTrainerTsallis_q10 = _mk("nnUNetTrainerTsallis_q10", 1.0)   # arm B: implementation control
    nnUNetTrainerTsallis_q07 = _mk("nnUNetTrainerTsallis_q07", 0.7)   # arm C
    nnUNetTrainerTsallis_q05 = _mk("nnUNetTrainerTsallis_q05", 0.5)   # arm D
    nnUNetTrainerTsallis_q03 = _mk("nnUNetTrainerTsallis_q03", 0.3)   # arm E
    nnUNetTrainerTsallis_q15 = _mk("nnUNetTrainerTsallis_q15", 1.5)   # arm F: mechanism control

    # 1-epoch variants: smoke tests only, to prove the custom loss runs on the GPU and to
    # measure per-epoch wall time before committing to the full training budget.
    nnUNetTrainerTsallis_q10_1ep = _mk("nnUNetTrainerTsallis_q10_1ep", 1.0, 1)
    nnUNetTrainerTsallis_q07_1ep = _mk("nnUNetTrainerTsallis_q07_1ep", 0.7, 1)
    nnUNetTrainerTsallis_q05_1ep = _mk("nnUNetTrainerTsallis_q05_1ep", 0.5, 1)
    nnUNetTrainerTsallis_q03_1ep = _mk("nnUNetTrainerTsallis_q03_1ep", 0.3, 1)
    nnUNetTrainerTsallis_q15_1ep = _mk("nnUNetTrainerTsallis_q15_1ep", 1.5, 1)

    # 250- and 500-epoch variants, used only if the arm-A learning curve justifies a
    # shorter budget than nnU-Net's 1000-epoch default.
    nnUNetTrainerTsallis_q10_500 = _mk("nnUNetTrainerTsallis_q10_500", 1.0, 500)
    nnUNetTrainerTsallis_q07_500 = _mk("nnUNetTrainerTsallis_q07_500", 0.7, 500)
    nnUNetTrainerTsallis_q05_500 = _mk("nnUNetTrainerTsallis_q05_500", 0.5, 500)
    nnUNetTrainerTsallis_q03_500 = _mk("nnUNetTrainerTsallis_q03_500", 0.3, 500)
    nnUNetTrainerTsallis_q15_500 = _mk("nnUNetTrainerTsallis_q15_500", 1.5, 500)

    nnUNetTrainerTsallis_q10_250 = _mk("nnUNetTrainerTsallis_q10_250", 1.0, 250)
    nnUNetTrainerTsallis_q07_250 = _mk("nnUNetTrainerTsallis_q07_250", 0.7, 250)
    nnUNetTrainerTsallis_q05_250 = _mk("nnUNetTrainerTsallis_q05_250", 0.5, 250)
    nnUNetTrainerTsallis_q03_250 = _mk("nnUNetTrainerTsallis_q03_250", 0.3, 250)
    nnUNetTrainerTsallis_q15_250 = _mk("nnUNetTrainerTsallis_q15_250", 1.5, 250)

    # 50-epoch probes used only to test whether a loss composition collapses to an
    # all-background solution. Arm A reaches pseudo-Dice ~0.29 and arm B ~0.28 by epoch 50,
    # while the collapsed q=0.7 arm held exactly 0.0 for 157 epochs, so 50 epochs separates
    # a healthy arm from a collapsing one without committing a full budget.
    nnUNetTrainerTsallis_q07_50 = _mk("nnUNetTrainerTsallis_q07_50", 0.7, 50)
    # q=0.6 localises the collapse boundary, which the probes bracketed to (0.5, 0.7).
    nnUNetTrainerTsallis_q06_50 = _mk("nnUNetTrainerTsallis_q06_50", 0.6, 50)
    nnUNetTrainerTsallis_q05_50 = _mk("nnUNetTrainerTsallis_q05_50", 0.5, 50)
    nnUNetTrainerTsallis_q03_50 = _mk("nnUNetTrainerTsallis_q03_50", 0.3, 50)

    # ----------------------------------------------------------------------------------
    # Masked-Dice arms. The soft-Dice term is zeroed on units with no ground-truth
    # foreground, removing the degenerate reward that collapses bounded low-q losses.
    # See nnunet_masked_dice. Candidate protocol amendment 3; applies to every arm
    # including the baseline, which is why nnUNetTrainerMaskedDice exists above.
    # ----------------------------------------------------------------------------------
    nnUNetTrainerTsallisM_q10 = _mk("nnUNetTrainerTsallisM_q10", 1.0, None, True)
    nnUNetTrainerTsallisM_q07 = _mk("nnUNetTrainerTsallisM_q07", 0.7, None, True)
    nnUNetTrainerTsallisM_q05 = _mk("nnUNetTrainerTsallisM_q05", 0.5, None, True)
    nnUNetTrainerTsallisM_q03 = _mk("nnUNetTrainerTsallisM_q03", 0.3, None, True)
    nnUNetTrainerTsallisM_q15 = _mk("nnUNetTrainerTsallisM_q15", 1.5, None, True)

    # 50-epoch masked probes, read against the unmasked probes of the same q.
    nnUNetTrainerTsallisM_q05_50 = _mk("nnUNetTrainerTsallisM_q05_50", 0.5, 50, True)
    nnUNetTrainerTsallisM_q03_50 = _mk("nnUNetTrainerTsallisM_q03_50", 0.3, 50, True)

    # ----------------------------------------------------------------------------------
    # Balanced-composition arms. Protocol amendment 3: every batch is one lesion-bearing
    # and one lesion-free case, so the soft-Dice degenerate optimum on a foreground-free
    # batch is never available, while lesion-free exposure stays at 50% of slots. See
    # nnunet_balanced_sampler for the measured justification. These arms differ from the
    # ones above in sampling only; loss, architecture, schedule and augmentation are
    # identical.
    # ----------------------------------------------------------------------------------
    from nnunetv2.training.nnUNetTrainer.variants.nnunet_balanced_sampler import (
        BalancedBatchMixin,
    )

    def _bal(name, base):
        return type(name, (BalancedBatchMixin, base), {})

    nnUNetTrainerBal = _bal("nnUNetTrainerBal", nnUNetTrainer)                  # arm A
    nnUNetTrainerTsallisBal_q10 = _bal("nnUNetTrainerTsallisBal_q10", nnUNetTrainerTsallis_q10)  # arm B
    nnUNetTrainerTsallisBal_q07 = _bal("nnUNetTrainerTsallisBal_q07", nnUNetTrainerTsallis_q07)  # arm C
    nnUNetTrainerTsallisBal_q05 = _bal("nnUNetTrainerTsallisBal_q05", nnUNetTrainerTsallis_q05)  # arm D
    nnUNetTrainerTsallisBal_q03 = _bal("nnUNetTrainerTsallisBal_q03", nnUNetTrainerTsallis_q03)  # arm E
    nnUNetTrainerTsallisBal_q15 = _bal("nnUNetTrainerTsallisBal_q15", nnUNetTrainerTsallis_q15)  # arm F

    # 50-epoch balanced probes, for the same collapse screen as the unbalanced ones.
    nnUNetTrainerTsallisBal_q07_50 = _bal("nnUNetTrainerTsallisBal_q07_50", nnUNetTrainerTsallis_q07_50)
    nnUNetTrainerTsallisBal_q03_50 = _bal("nnUNetTrainerTsallisBal_q03_50", nnUNetTrainerTsallis_q03_50)

except ImportError:                     # nnunetv2 absent (local dev / unit testing)
    nnUNetTrainerTsallis = None
