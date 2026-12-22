"""Correctness tests for TsallisCrossEntropyLoss. Must all pass before any GPU run."""
import math

import pytest

torch = pytest.importorskip("torch", reason="needs PyTorch")
nn = torch.nn

from nnunet_tsallis_loss import TsallisCrossEntropyLoss as T  # noqa: E402

torch.manual_seed(0)
B, C, S = 2, 2, (4, 5, 6)
logits = torch.randn(B, C, *S, dtype=torch.float64) * 3
target = torch.randint(0, C, (B, 1, *S))
p = torch.softmax(logits, 1).gather(1, target).squeeze(1)      # probability of the true class


def test_q1_reproduces_pytorch_cross_entropy():
    """Arm B (q = 1) must equal arm A."""
    ce = nn.CrossEntropyLoss()(logits, target[:, 0])
    assert torch.allclose(ce, T(q=1.0)(logits, target), atol=1e-10)


@pytest.mark.parametrize("q, closed", [
    (0.5, lambda p: 2 * (1 - p.sqrt())),
    (0.0, lambda p: 1 - p),                                    # mean absolute error
    (0.3, lambda p: (1 - p ** 0.7) / 0.7),
    (1.5, lambda p: (1 - p ** -0.5) / -0.5),
])
def test_closed_forms(q, closed):
    assert torch.allclose(T(q=q)(logits, target), closed(p).mean(), atol=1e-9)


@pytest.mark.parametrize("qt", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_equivalence_with_generalized_cross_entropy(qt):
    """Tsallis q_T equals GCE with q_G = 1 - q_T (q = 0.5 is the fixed point)."""
    qg = 1 - qt
    assert torch.allclose(T(q=qt)(logits, target), ((1 - p ** qg) / qg).mean(), atol=1e-9)


def test_continuous_across_q1():
    """The loss varies smoothly with q (slope about 4.5 here), so a one-sided difference is not
    the test: the q = 1 branch must sit on the midpoint of its neighbours to second order."""
    lo, mid, hi = (T(q=qq)(logits, target).item() for qq in (0.999, 1.0, 1.001))
    assert abs(mid - 0.5 * (lo + hi)) < 1e-5


def test_version1_form_is_discontinuous_at_q1():
    """The same probe on the first manuscript's formulation, which overrode q = 1 with -log p.
    Documents the defect that this implementation removes."""
    def v1(qq):
        return (-torch.log(p)).mean().item() if qq == 1.0 else ((1 - p ** qq) / qq).mean().item()
    assert abs(v1(1.0) - 0.5 * (v1(0.999) + v1(1.001))) > 0.1


def test_boundedness():
    """The supremum is 1/(1-q) for q < 1; the loss is unbounded for q >= 1."""
    hard = torch.tensor([[[-50.0], [50.0]]], dtype=torch.float64).reshape(1, 2, 1)
    tgt0 = torch.zeros(1, 1, 1, dtype=torch.long)          # the true class has p close to 0
    for q in [0.0, 0.3, 0.5, 0.7]:
        assert T(q=q, eps=1e-30)(hard, tgt0).item() <= 1 / (1 - q) + 1e-6, q
    assert T(q=1.5)(hard, tgt0).item() > 10


def test_gradients_finite_and_ordered():
    """On a hard voxel |dL/dp| = p^-q, so the gradient grows with q."""
    g = {}
    for q in [0.5, 1.0, 1.5]:
        x = logits.clone().requires_grad_(True)
        T(q=q)(x, target).backward()
        g[q] = x.grad.abs().max().item()
        assert math.isfinite(g[q]), q
    assert g[0.5] < g[1.0] < g[1.5]


@pytest.mark.parametrize("q", [0.3, 0.5, 0.7, 1.0, 1.5])
def test_stable_at_saturated_logits(q):
    """No NaN or Inf in the forward or backward pass at |logit| around 200, including q > 1."""
    torch.manual_seed(7)
    x = (torch.randn(B, C, *S, dtype=torch.float64) * 200).requires_grad_(True)
    out = T(q=q)(x, target); out.backward()
    assert torch.isfinite(out).all().item() and torch.isfinite(x.grad).all().item()


def test_ignore_index_excluded_from_mean():
    tg = target.clone(); tg[:, :, 0] = -100
    sub = T(q=0.5, ignore_index=-100)(logits, tg)
    kept = (tg != -100)
    closed = ((2 * (1 - p.sqrt())) * kept[:, 0]).sum() / kept.sum()
    assert torch.allclose(sub, closed, atol=1e-9)
    assert torch.isfinite(T(q=0.5, ignore_index=-100)(logits, torch.full_like(target, -100))).item()


def test_accepts_target_without_channel_axis():
    assert torch.allclose(T(q=0.5)(logits, target), T(q=0.5)(logits, target[:, 0]), atol=1e-12)


def test_negative_q_refused():
    """Negative q is the non-concave regime; the first manuscript's q = 1.5 mapped there."""
    with pytest.raises(ValueError):
        T(q=-0.5)


def test_float32_agrees_with_float64():
    """Training runs in mixed precision; the tests above are in float64."""
    assert abs(T(q=0.5)(logits.float(), target).item() - T(q=0.5)(logits, target).item()) < 1e-6


# The log-space clamp must apply only for q > 1. Applied at q <= 1 it zeroes the gradient of
# confidently wrong voxels, the ones carrying the largest cross-entropy gradient, and silently
# replaces Shannon cross-entropy with a truncated surrogate. Regression tests for the Phase 1
# arm B defect.
def _batch(scale, seed):
    torch.manual_seed(seed)
    x = (torch.randn(2, 2, 10, 10, 10) * scale).requires_grad_(True)
    y = torch.randint(0, 2, (2, 1, 10, 10, 10))
    return x, y


@pytest.mark.parametrize("scale", [1.0, 6.0, 10.0, 40.0, 100.0])
def test_q1_equals_nnunet_cross_entropy_in_value_and_gradient(scale):
    rce = pytest.importorskip("nnunetv2.training.loss.robust_ce_loss", reason="needs nnU-Net")
    x, y = _batch(scale, seed=0)
    a = T(q=1.0)(x, y)
    ga = torch.autograd.grad(a, x, retain_graph=True)[0]
    x2 = x.detach().clone().requires_grad_(True)
    b = rce.RobustCrossEntropyLoss()(x2, y)
    gb = torch.autograd.grad(b, x2)[0]
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), f"{a.item():.6f} vs {b.item():.6f}"
    assert torch.allclose(ga, gb, atol=1e-7), f"max diff {(ga - gb).abs().max().item():.3e}"


@pytest.mark.parametrize("scale", [40.0, 100.0])
def test_q15_stays_finite_where_the_unguarded_form_overflows(scale):
    x, y = _batch(scale, seed=1)
    v = T(q=1.5)(x, y)
    g = torch.autograd.grad(v, x)[0]
    assert bool(torch.isfinite(v)) and bool(torch.isfinite(g).all())


@pytest.mark.parametrize("q", [0.3, 0.5, 0.7])
def test_q_below_1_needs_no_guard(q):
    """Finite value and bounded gradient without the clamp, at logit scale 100."""
    x, y = _batch(100.0, seed=2)
    v = T(q=q)(x, y)
    g = torch.autograd.grad(v, x)[0]
    assert bool(torch.isfinite(v)) and bool(torch.isfinite(g).all()) and g.abs().max().item() < 1.0

