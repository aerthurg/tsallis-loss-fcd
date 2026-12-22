"""Decision-logic tests for eval_budget_ladder.decide, on synthetic per-case frames.

These cover the rule, not the metrics (those are covered by test_eval_modules.py):
the ordering, the equivalence test, the sensitivity guard and the fallback.
"""
import numpy as np
import pandas as pd

import eval_budget_ladder as L

REF, C250, C500 = "nnUNetTrainer", "nnUNetTrainer_250epochs", "nnUNetTrainer_500epochs"


def make(arm, fp_fcd, fp_hc, det_rate, n_fcd=17, n_hc=17, seed=0):
    r = np.random.default_rng(seed)
    k = int(round(det_rate * n_fcd))
    flags = [True] * k + [False] * (n_fcd - k)
    rows = [dict(arm=arm, case_id=f"F{i:02d}", group="fcd", fp_clusters=int(r.poisson(fp_fcd)),
                 fp_vol_mm3=100.0, detected=flags[i], dsc=0.45, clean=np.nan)
            for i in range(n_fcd)]
    rows += [dict(arm=arm, case_id=f"H{i:02d}", group="hc", fp_clusters=int(r.poisson(fp_hc)),
                  fp_vol_mm3=50.0, detected=np.nan, dsc=np.nan, clean=False)
             for i in range(n_hc)]
    return pd.DataFrame(rows)


def test_identical_candidate_accepted_cheapest_chosen():
    df = pd.concat([make(REF, 4, 3, 0.70, seed=1), make(C250, 4, 3, 0.70, seed=1),
                    make(C500, 4, 3, 0.70, seed=1)])
    _, _, chosen = L.decide(df, REF, [C250, C500])
    assert chosen == C250


def test_fp_inequivalent_candidate_rejected_next_tried():
    df = pd.concat([make(REF, 4, 3, 0.70, seed=1), make(C250, 12, 9, 0.70, seed=2),
                    make(C500, 4, 3, 0.70, seed=1)])
    _, _, chosen = L.decide(df, REF, [C250, C500])
    assert chosen == C500


def test_sensitivity_guard_rejects_detection_drop():
    """Equivalent in false positives but detection 18 percentage points down."""
    df = pd.concat([make(REF, 4, 3, 0.70, seed=1), make(C250, 4, 3, 0.52, seed=1),
                    make(C500, 4, 3, 0.70, seed=1)])
    _, t, chosen = L.decide(df, REF, [C250, C500])
    row = t[t.candidate == C250].iloc[0]
    assert chosen == C500 and not row.detection_guard_pass and row.fp_equivalent


def test_both_fail_reference_budget_retained():
    df = pd.concat([make(REF, 4, 3, 0.70, seed=1), make(C250, 14, 11, 0.40, seed=3),
                    make(C500, 12, 10, 0.45, seed=4)])
    _, _, chosen = L.decide(df, REF, [C250, C500])
    assert chosen == REF


def test_margin_is_relative_to_reference_fp_rate():
    df = pd.concat([make(REF, 8, 8, 0.70, seed=5), make(C250, 8, 8, 0.70, seed=5)])
    _, t, _ = L.decide(df, REF, [C250])
    assert np.isclose(t.iloc[0].fp_margin_abs, 0.25 * t.iloc[0].fp_mean_reference)


def test_equivalence_is_decided_against_the_margin():
    """A uniform shift just inside the margin passes, just outside fails."""
    r = np.random.default_rng(11); y = r.poisson(4.0, 34)
    inside = L.tost_paired(y + 1, y, 0.25 * y.mean() + 0.5)
    outside = L.tost_paired(y + 3, y, 0.25 * y.mean())
    assert inside < 0.05 <= outside

