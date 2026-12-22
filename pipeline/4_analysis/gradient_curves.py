"""Loss gradient as a function of the predicted probability (Fig. 4c; results/tables/gradient_curves.csv).

Differentiates the installed TsallisCrossEntropyLoss with autograd at 400 probabilities and compares
the result with the analytic gradient -p^(1-q) (1-p) of equation (2) in the paper.

Needs  torch and pipeline/2_training/nnunet_tsallis_loss.py (with nnU-Net installed, as in the training environment)
Output results/tables/gradient_curves.csv

Recovered from the command run on the GPU container on 2026-12-10 (Claude Science record C718).
"""
import sys
import csv

import numpy as np
import torch

from _common import parser

a = parser(__doc__).parse_args()
out = a.out or a.root / "results" / "tables"
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(a.root / "pipeline" / "2_training"))
from nnunet_tsallis_loss import TsallisCrossEntropyLoss  # noqa: E402

ps = np.logspace(-12, np.log10(0.999), 400)
qs = [0.3, 0.5, 0.7, 1.0, 1.5]
rows = [["p"] + [f"grad_q{q}" for q in qs] + [f"analytic_q{q}" for q in qs]]
maxdev = {q: 0.0 for q in qs}
for p in ps:
    t = float(np.log(p / (1 - p)))  # logit z1 such that softmax([0, z1])[1] = p
    g, an = [], []
    for q in qs:
        z = torch.tensor([[0.0, t]], dtype=torch.float64, requires_grad=True)
        loss = TsallisCrossEntropyLoss(q=q)(z, torch.tensor([1]))
        loss.backward()
        gi = float(z.grad[0, 1])
        ai = -(p ** (1.0 - q)) * (1.0 - p)
        g.append(gi)
        an.append(ai)
        if abs(ai) > 0:
            maxdev[q] = max(maxdev[q], abs(gi - ai) / max(abs(ai), 1e-300))
    rows.append([p] + g + an)
csv.writer(open(out / "gradient_curves.csv", "w", newline="")).writerows(rows)
for q in qs:
    print(f"q={q}: max relative deviation autograd vs analytic {maxdev[q]:.3e}")
