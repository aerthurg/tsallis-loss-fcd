#!/usr/bin/env python
"""Epoch-budget ladder: pick the training length on the study's own endpoint.

Three arm A models (250 / 500 / 1000 epochs) trained on the SAME frozen fold-0 split,
differing only in num_epochs, are compared on the pre-registered Phase 1 screening
endpoint rather than on nnU-Net's internal pseudo-Dice.

Pre-specified decision rule (fixed before the numbers were seen):
  1. FP equivalence: candidate is accepted only if a paired TOST against the 1000-epoch
     model rejects non-equivalence at a margin of FP_REL_MARGIN x the reference mean
     FP clusters/scan. Failing to reject a DIFFERENCE is not evidence of equivalence,
     so the test is run in the equivalence direction.
  2. Sensitivity guard: lesion detection rate must not fall more than DET_MARGIN below
     the reference (the guard already pre-registered for Phase 1 arm selection).
  3. Candidates are tried cheapest-first; the first to pass both is locked. If none
     passes, the 1000-epoch budget stands.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "3_evaluation"))  # eval_internal
import eval_internal
from eval_stats import wilson, boot_ci

FP_REL_MARGIN = 0.25     # 25 % relative, on mean FP clusters/scan
DET_MARGIN    = 0.05     # 5 percentage points


def tost_paired(x, y, margin):
    """Two one-sided tests for |median(x-y)| < margin. Returns max of the two p-values.

    All-zero differences mean the two arms are identical case by case: equivalence holds
    exactly and wilcoxon would raise, so short-circuit to p=0.
    """
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.allclose(d, 0):
        return 0.0
    p_lo = wilcoxon(d + margin, alternative="greater")[1]
    p_hi = wilcoxon(d - margin, alternative="less")[1]
    return float(max(p_lo, p_hi))


def summarise(df):
    """Per-budget summary over the fold-0 validation split (FCD + HC)."""
    out = []
    for arm, g in df.groupby("arm", sort=False):
        fcd = g[g.group == "fcd"]
        hc = g[g.group != "fcd"]
        det_k = int(fcd.detected.sum()) if "detected" in fcd else 0
        det_n = len(fcd)
        clean_k = int(hc.clean.sum()) if "clean" in hc and len(hc) else 0
        lo, hi = wilson(det_k, det_n) if det_n else (np.nan, np.nan)
        slo, shi = wilson(clean_k, len(hc)) if len(hc) else (np.nan, np.nan)
        out.append({
            "arm": arm, "n_cases": len(g), "n_fcd": det_n, "n_hc": len(hc),
            "fp_per_scan": float(g.fp_clusters.mean()),
            "fp_per_scan_fcd": float(fcd.fp_clusters.mean()) if det_n else np.nan,
            "fp_per_scan_hc": float(hc.fp_clusters.mean()) if len(hc) else np.nan,
            "fp_vol_mm3_mean": float(g.fp_vol_mm3.mean()),
            "detection_rate": det_k / det_n if det_n else np.nan,
            "detection_ci_lo": lo, "detection_ci_hi": hi,
            "hc_specificity": clean_k / len(hc) if len(hc) else np.nan,
            "hc_specificity_ci_lo": slo, "hc_specificity_ci_hi": shi,
            "dsc_mean": float(fcd.dsc.mean()) if det_n else np.nan,
            "dsc_median": float(fcd.dsc.median()) if det_n else np.nan,
        })
    return pd.DataFrame(out)


def decide(df, ref_arm, candidates, fp_rel_margin=FP_REL_MARGIN, det_margin=DET_MARGIN):
    """Apply the pre-specified rule. `df` is the per-case frame for all budgets."""
    s = summarise(df).set_index("arm")
    ref_fp = s.loc[ref_arm, "fp_per_scan"]
    ref_det = s.loc[ref_arm, "detection_rate"]
    margin = fp_rel_margin * ref_fp
    piv_fp = df.pivot_table(index="case_id", columns="arm", values="fp_clusters").dropna()

    tests, chosen = [], ref_arm
    for cand in candidates:
        if cand not in piv_fp.columns:
            tests.append({"candidate": cand, "status": "missing"})
            continue
        x, y = piv_fp[cand].values, piv_fp[ref_arm].values
        p_tost = tost_paired(x, y, margin)
        lo, hi, method = boot_ci(x, y)   # returns (lo, hi, method); method records BCa vs percentile
        det_delta = s.loc[cand, "detection_rate"] - ref_det
        fp_ok = p_tost < 0.05
        det_ok = det_delta >= -det_margin
        rec = {"candidate": cand, "reference": ref_arm, "n_pairs": int(len(x)),
               "fp_margin_abs": float(margin), "fp_rel_margin": fp_rel_margin,
               "fp_mean_candidate": float(s.loc[cand, "fp_per_scan"]),
               "fp_mean_reference": float(ref_fp),
               "fp_median_paired_diff": float(np.median(x - y)),
               "fp_diff_ci_lo": lo, "fp_diff_ci_hi": hi, "ci_method": method,
               "p_tost_equivalence": p_tost, "fp_equivalent": bool(fp_ok),
               "detection_candidate": float(s.loc[cand, "detection_rate"]),
               "detection_reference": float(ref_det),
               "detection_delta_pp": float(100 * det_delta),
               "detection_guard_pass": bool(det_ok),
               "passes": bool(fp_ok and det_ok)}
        tests.append(rec)
        if rec["passes"] and chosen == ref_arm:
            chosen = cand
            break
    return s.reset_index(), pd.DataFrame(tests), chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--dataset", default="Dataset501_BonnFCD")
    ap.add_argument("--config", default="3d_fullres")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--reference", default="nnUNetTrainer")
    ap.add_argument("--candidates", nargs="+",
                    default=["nnUNetTrainer_250epochs", "nnUNetTrainer_500epochs"])
    ap.add_argument("--out-prefix", default="ladder")
    a = ap.parse_args()

    frames = []
    for arm in [a.reference] + a.candidates:
        d = os.path.join(a.results_root, a.dataset,
                         f"{arm}__nnUNetPlans__{a.config}", "fold_0", "validation")
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{arm}: no validation folder at {d}")
        f = eval_internal.evaluate(d, a.labels, a.cohort, arm)
        if f.empty:
            raise RuntimeError(f"{arm}: evaluate() returned no rows from {d}")
        print(f"{arm}: {len(f)} cases from {d}")
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(f"{a.out_prefix}_percase.csv", index=False)

    summary, tests, chosen = decide(df, a.reference, a.candidates)
    summary.to_csv(f"{a.out_prefix}_summary.csv", index=False)
    tests.to_csv(f"{a.out_prefix}_tests.csv", index=False)
    json.dump({"chosen_budget_trainer": chosen,
               "rule": {"fp_rel_margin": FP_REL_MARGIN, "det_margin_pp": 100 * DET_MARGIN,
                        "order": a.candidates, "reference": a.reference}},
              open(f"{a.out_prefix}_decision.json", "w"), indent=2)
    print("\n==== SUMMARY ====\n", summary.to_string(index=False))
    print("\n==== EQUIVALENCE TESTS ====\n", tests.to_string(index=False))
    print("\n==== CHOSEN BUDGET ====", chosen)


if __name__ == "__main__":
    main()
