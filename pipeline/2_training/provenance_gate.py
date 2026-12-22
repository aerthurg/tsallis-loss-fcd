#!/usr/bin/env python
"""Provenance gate: run before any GPU training in this study.

Two checks, both abort-on-failure:
  1. splits_final.json still hashes to the frozen value
  2. Tsallis q=1 reproduces stock cross-entropy in VALUE and GRADIENT at every logit
     scale in the project sweep (1, 6, 10, 40, 100)

The scale sweep is not decoration. The original clamp defect was missed because the
unit test used logits at scale 3, below where the clamp engaged; it first diverges at
scale 6 and reaches 45% of voxels by scale 100. A gate that samples only 1, 10, 100
would still have caught that particular bug, but it does not cover the point the
project policy names, so the full five are checked here.
"""
import hashlib, os, sys
import torch
from nnunetv2.training.nnUNetTrainer.variants.nnunet_tsallis_loss import TsallisCrossEntropyLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss

EXPECTED_SPLITS_SHA = "f20bf079d7626e9884c1a9eb8f915c3318c989b2f585a0c0be612bfdcc884ae4"
SCALES = (1.0, 6.0, 10.0, 40.0, 100.0)

p = os.path.join(os.environ["nnUNet_preprocessed"], "Dataset501_BonnFCD", "splits_final.json")
sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
if sha != EXPECTED_SPLITS_SHA:
    sys.exit(f"ABORT: splits_final.json changed: {sha} != {EXPECTED_SPLITS_SHA}")
print("splits_final.json verified:", sha)

torch.manual_seed(0)
ce = RobustCrossEntropyLoss()
for s in SCALES:
    x = (torch.randn(2, 2, 12, 12, 12) * s).requires_grad_(True)
    y = torch.randint(0, 2, (2, 1, 12, 12, 12))
    a = TsallisCrossEntropyLoss(q=1.0)(x, y)
    ga = torch.autograd.grad(a, x, retain_graph=True)[0]
    x2 = x.detach().clone().requires_grad_(True)
    b = ce(x2, y)
    gb = torch.autograd.grad(b, x2)[0]
    vd = abs(a.item() - b.item())
    gd = (ga - gb).abs().max().item()
    if not (vd < 1e-4 and gd < 1e-7):
        sys.exit(f"ABORT: q=1 does not reproduce CE at logit scale {s:g} "
                 f"(value diff {vd:.3e}, max grad diff {gd:.3e})")
    print(f"  logit scale {s:>5g}: value diff {vd:.3e}, max grad diff {gd:.3e}  OK")
print("q=1 reproduces stock CE in value and gradient at logit scales 1, 6, 10, 40, 100")
