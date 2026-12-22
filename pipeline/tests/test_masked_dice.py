"""Correctness tests for ForegroundMaskedSoftDiceLoss. Must all pass before any GPU run.

Two obligations:
  1. On a unit that contains foreground the masked loss must be bit-identical to nnU-Net's own
     MemoryEfficientSoftDiceLoss, in value and in gradient, across the project's logit-scale
     sweep. The masked class copies upstream's forward, so this guards against that copy drifting.
  2. On a foreground-free unit the Dice contribution must be exactly 0 with exactly zero
     gradient, while the compound loss still back-propagates through the cross-entropy or
     Tsallis term.
"""
import pytest

torch = pytest.importorskip("torch", reason="needs PyTorch")
MemoryEfficientSoftDiceLoss = pytest.importorskip(
    "nnunetv2.training.loss.dice", reason="needs nnU-Net").MemoryEfficientSoftDiceLoss
ForegroundMaskedSoftDiceLoss = pytest.importorskip(
    "nnunetv2.training.nnUNetTrainer.variants.nnunet_masked_dice",
    reason="needs the trainers installed in nnU-Net (pipeline/2_training/install_trainers.py)",
).ForegroundMaskedSoftDiceLoss

from nnunet_tsallis_loss import TsallisCrossEntropyLoss  # noqa: E402

SCALES = (1, 6, 10, 40, 100)


def mk(scale, n_fg, shape=(2, 2, 6, 7, 8), seed=0):
    torch.manual_seed(seed)
    b = shape[0]
    logits = (torch.randn(*shape, dtype=torch.float64) * scale).requires_grad_(True)
    y = torch.zeros((b, 1, *shape[2:]), dtype=torch.long)
    if n_fg:
        flat = y.view(b, 1, -1)
        flat[:, 0, :n_fg] = 1
    return logits, y


def val_and_grad(loss_cls, logits, y, batch_dice):
    loss = loss_cls(apply_nonlin=lambda z: torch.softmax(z, 1), batch_dice=batch_dice,
                    do_bg=False, smooth=1e-5, ddp=False)(logits, y)
    g = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    return float(loss), g


@pytest.mark.parametrize("batch_dice", [True, False])
@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("n_fg", [1, 5, 50])
def test_foreground_present_identical_to_upstream(batch_dice, scale, n_fg):
    v_up, g_up = val_and_grad(MemoryEfficientSoftDiceLoss, *mk(scale, n_fg), batch_dice)
    v_ms, g_ms = val_and_grad(ForegroundMaskedSoftDiceLoss, *mk(scale, n_fg), batch_dice)
    assert abs(v_up - v_ms) == 0.0
    assert float((g_up - g_ms).abs().max()) == 0.0


@pytest.mark.parametrize("batch_dice", [True, False])
@pytest.mark.parametrize("scale", SCALES)
def test_foreground_absent_dice_and_gradient_exactly_zero(batch_dice, scale):
    v_ms, g_ms = val_and_grad(ForegroundMaskedSoftDiceLoss, *mk(scale, 0), batch_dice)
    assert v_ms == 0.0
    assert float(g_ms.abs().max()) == 0.0


@pytest.mark.parametrize("q", [1.0, 0.7, 0.5, 0.3])
def test_compound_loss_still_trains_on_a_foreground_free_batch(q):
    logits, y = mk(10, 0)
    dice = ForegroundMaskedSoftDiceLoss(apply_nonlin=lambda z: torch.softmax(z, 1),
                                        batch_dice=True, do_bg=False, smooth=1e-5,
                                        ddp=False)(logits, y)
    ce = TsallisCrossEntropyLoss(q=q, ignore_index=-100)(logits, y[:, 0])
    g = torch.autograd.grad(dice + ce, logits)[0]
    assert float(g.abs().max()) > 0.0


def test_mixed_batch_averages_over_the_foreground_bearing_sample_only():
    """With batch_dice=False, sample 0 has foreground and sample 1 does not."""
    torch.manual_seed(3)
    logits = (torch.randn(2, 2, 6, 7, 8, dtype=torch.float64) * 5).requires_grad_(True)
    y = torch.zeros((2, 1, 6, 7, 8), dtype=torch.long)
    y.view(2, 1, -1)[0, 0, :7] = 1
    v_mixed, _ = val_and_grad(ForegroundMaskedSoftDiceLoss, logits, y, False)
    logits1 = logits.detach()[:1].clone().requires_grad_(True)
    v_only0, _ = val_and_grad(ForegroundMaskedSoftDiceLoss, logits1, y[:1], False)
    assert abs(v_mixed - v_only0) < 1e-12

