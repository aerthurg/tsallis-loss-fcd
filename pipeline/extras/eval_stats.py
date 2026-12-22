#!/usr/bin/env python
"""Paired statistics, confidence intervals, effect sizes and FROC curves across arms.

Design commitments (fixed before any run):
  * two-tailed Wilcoxon signed-rank on patient-level paired OOF values (same subjects, same folds)
  * Holm-Bonferroni across the arm-vs-baseline family, per metric
  * rank-biserial effect size + BCa bootstrap 95% CI on the median paired difference
  * Wilson CIs for every proportion
  * a TOST equivalence test for the "no loss of overlap" claim, because a non-significant
    Wilcoxon is NOT evidence of equivalence (this was a V1 error)
"""
import argparse, json, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, bootstrap
from statsmodels.stats.proportion import proportion_confint

RNG = np.random.default_rng(42)
NBOOT = 10000


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo, hi = proportion_confint(k, n, method="wilson")
    return float(lo), float(hi)


def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().values
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci(x, y, n=NBOOT):
    """95% CI on the median paired difference. Returns (lo, hi, method).

    BCa is preferred, but its acceleration term is undefined when the jackknife
    distribution of the statistic is degenerate - which is the normal case here, because
    FP-cluster differences are small tied integers and the jackknife median barely moves.
    scipy then returns NaN, so each row records which interval it actually got rather than
    the manuscript claiming BCa throughout.
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    med = float(np.median(d))
    if d.size < 3 or np.ptp(d) == 0:
        return med, med, "degenerate"
    stat = lambda a, axis: np.median(a, axis=axis)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = bootstrap((d,), stat, vectorized=True, n_resamples=n, method="BCa",
                            confidence_level=0.95, random_state=42)
        lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
        if np.isfinite(lo) and np.isfinite(hi):
            return lo, hi, "BCa"
    except Exception:
        pass
    res = bootstrap((d,), stat, vectorized=True, n_resamples=n, method="percentile",
                    confidence_level=0.95, random_state=42)
    return (float(res.confidence_interval.low), float(res.confidence_interval.high),
            "percentile")


def holm(pvals, labels):
    order = np.argsort(pvals)
    m, adj = len(pvals), np.empty(len(pvals))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return {labels[i]: float(adj[i]) for i in range(m)}


def tost(x, y, margin):
    """Two one-sided tests for equivalence of paired samples within +/- margin."""
    d = np.asarray(x) - np.asarray(y)
    p_lo = wilcoxon(d - (-margin), alternative="greater")[1]
    p_hi = wilcoxon(d - margin, alternative="less")[1]
    return float(max(p_lo, p_hi))


def compare(df, baseline, metrics, equiv_margin=None):
    arms = [a for a in df.arm.unique() if a != baseline]
    out = []
    for metric in metrics:
        piv = df.pivot_table(index="case_id", columns="arm", values=metric).dropna()
        if baseline not in piv or piv.empty:
            continue
        raw, labs = [], []
        for arm in arms:
            if arm not in piv:
                continue
            x, y = piv[arm].values, piv[baseline].values
            p = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")[1] \
                if np.any(x != y) else 1.0
            lo, hi, ci_method = boot_ci(x, y)
            rec = {"metric": metric, "arm": arm, "n_pairs": len(x),
                   "median_baseline": float(np.median(y)), "median_arm": float(np.median(x)),
                   "median_diff": float(np.median(x - y)), "ci95_lo": lo, "ci95_hi": hi,
                   "ci_method": ci_method,
                   "rank_biserial": rank_biserial(x, y), "p_raw": float(p)}
            if equiv_margin and metric in equiv_margin:
                rec["p_tost_equivalence"] = tost(x, y, equiv_margin[metric])
                rec["equiv_margin"] = equiv_margin[metric]
            raw.append(p); labs.append(arm); out.append(rec)
        adj = holm(raw, labs)
        for rec in out:
            if rec["metric"] == metric:
                rec["p_holm"] = adj[rec["arm"]]
    return pd.DataFrame(out)


def froc(df_prob, thresholds):
    """Detection sensitivity vs mean extra-resection FP clusters/scan across thresholds."""
    pts = []
    for t in thresholds:
        s = df_prob[df_prob.threshold == t]
        pts.append({"threshold": t,
                    "sensitivity": s[s.group.isin(["fcd", "fcd2"])].detected.mean(),
                    "mean_fp_per_scan": s.fp_clusters.mean()})
    return pd.DataFrame(pts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="per-arm CSVs from eval_internal/external")
    ap.add_argument("--baseline", default="A_dice_ce")
    ap.add_argument("--metrics", nargs="+", default=["fp_clusters", "fp_vol_mm3", "dsc", "precision", "recall"])
    ap.add_argument("--equiv-margin", type=json.loads, default='{"dsc": 0.05}')
    ap.add_argument("--out", default="stats_comparison.csv")
    a = ap.parse_args()
    df = pd.concat([pd.read_csv(f) for f in a.inputs], ignore_index=True)
    res = compare(df, a.baseline, a.metrics,
                  a.equiv_margin if isinstance(a.equiv_margin, dict) else json.loads(a.equiv_margin))
    res.to_csv(a.out, index=False)
    print(res.to_string(index=False))
    # proportions with Wilson CIs
    for arm, g in df.groupby("arm"):
        for col, sub in [("detected", g[g.group.isin(["fcd", "fcd2"])]),
                         ("clean", g[g.group == "hc"])]:
            if col in sub and sub[col].notna().any():
                k, n = int(sub[col].sum()), int(sub[col].notna().sum())
                lo, hi = wilson(k, n)
                print(f"{arm:22s} {col:9s} {k}/{n} = {k/n*100:5.1f}%  95% CI [{lo*100:.1f}, {hi*100:.1f}]")
    print("wrote", a.out)
