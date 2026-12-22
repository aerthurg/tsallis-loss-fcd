#!/usr/bin/env python
"""Phase 1 screening: apply the pre-registered selection criteria across arms A-F.

Criteria, fixed before any run (README section "Pre-registered Phase 1 selection criteria"):
  1. PRIMARY     lowest mean FP clusters/scan on the fold-0 validation split (17 FCD + 17 HC)
  2. GUARD       lesion detection rate must not fall more than 5 percentage points below A
  3. STABILITY   no NaN/Inf, no divergence, final validation pseudo-Dice within 10 % of A
  4. ADVANCE     exactly one Tsallis q (plus A) proceeds to Phase 2

Arm B (q = 1.0) is the implementation control and is NOT a Phase 2 candidate: it exists to
show the Tsallis path reproduces stock Dice+CE. Arm F (q = 1.5) is the mechanism control,
predicted to increase FPs; it is reported but is likewise not expected to win.

Every number here comes from eval_internal on the fold-0 validation predictions, which is
the same code path the budget ladder used, so the screening and the ladder are comparable.
"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "3_evaluation"))  # eval_internal
import eval_internal
from eval_stats import wilson, compare

DET_GUARD_PP = 0.05        # criterion 2
PDICE_TOL    = 0.10        # criterion 3
REFERENCE    = "nnUNetTrainer"
CONTROLS     = {"nnUNetTrainerTsallis_q10", "nnUNetTrainerTsallis_q15"}


def final_pseudo_dice(results_root, dataset, config, arm, tail=50):
    """Mean validation pseudo-Dice over the last `tail` epochs of the training log."""
    d = os.path.join(results_root, dataset, f"{arm}__nnUNetPlans__{config}", "fold_0")
    logs = sorted(f for f in os.listdir(d) if f.startswith("training_log_"))
    if not logs:
        return np.nan, False
    txt = open(os.path.join(d, logs[-1])).read()
    vals = [float(m) for m in re.findall(r"Pseudo dice \[np\.float32\(([-\d.]+)\)\]", txt)]
    # Keep the raw strings and convert defensively: nnU-Net writes "nan"/"inf" on a
    # diverged epoch, and float() turns those into non-finite values, which is exactly
    # what the stability criterion needs to see. An unparseable token is ignored rather
    # than crashing the screening of every other arm.
    losses = []
    for tok in re.findall(r"train_loss (\S+)", txt):
        try:
            losses.append(float(tok))
        except ValueError:
            continue
    finite = bool(losses) and all(np.isfinite(v) for v in losses)
    if not vals:
        return np.nan, False
    return float(np.mean(vals[-tail:])), finite


def screen(df, pdice, reference=REFERENCE):
    rows = []
    ref = df[df.arm == reference]
    ref_fcd = ref[ref.group == "fcd"]
    ref_det = ref_fcd.detected.mean()
    ref_pd = pdice.get(reference, (np.nan, False))[0]
    for arm, g in df.groupby("arm", sort=False):
        fcd = g[g.group == "fcd"]; hc = g[g.group != "fcd"]
        det = fcd.detected.mean()
        dlo, dhi = wilson(int(fcd.detected.sum()), len(fcd))
        pd_arm, finite = pdice.get(arm, (np.nan, False))
        rel = (pd_arm - ref_pd) / ref_pd if ref_pd and np.isfinite(ref_pd) and np.isfinite(pd_arm) else np.nan
        rows.append({
            "arm": arm,
            "fp_per_scan": float(g.fp_clusters.mean()),
            "fp_per_scan_fcd": float(fcd.fp_clusters.mean()),
            "fp_per_scan_hc": float(hc.fp_clusters.mean()),
            "fp_vol_mm3_mean": float(g.fp_vol_mm3.mean()),
            "detection_rate": float(det), "detection_ci_lo": dlo, "detection_ci_hi": dhi,
            "detection_delta_pp": float(100 * (det - ref_det)),
            "hc_specificity": float(hc.clean.mean()) if "clean" in hc else np.nan,
            "dsc_mean": float(fcd.dsc.mean()), "dsc_median": float(fcd.dsc.median()),
            "final_pseudo_dice": pd_arm, "pseudo_dice_rel_to_A": rel,
            "losses_finite": bool(finite),
            "guard_pass": bool(det >= ref_det - DET_GUARD_PP),
            "stability_pass": bool(finite and np.isfinite(rel) and abs(rel) <= PDICE_TOL),
            "is_control": arm in CONTROLS, "is_reference": arm == reference,
        })
    s = pd.DataFrame(rows)
    s["eligible"] = s.guard_pass & s.stability_pass & ~s.is_control & ~s.is_reference
    winner = (s[s.eligible].sort_values("fp_per_scan").arm.iloc[0]
              if s.eligible.any() else None)
    return s, winner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--dataset", default="Dataset501_BonnFCD")
    ap.add_argument("--config", default="3d_fullres")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out-prefix", default="phase1")
    a = ap.parse_args()

    frames, pdice = [], {}
    for arm in a.arms:
        d = os.path.join(a.results_root, a.dataset, f"{arm}__nnUNetPlans__{a.config}",
                         "fold_0", "validation")
        if not os.path.isdir(d):
            raise FileNotFoundError(f"{arm}: no validation folder at {d}")
        f = eval_internal.evaluate(d, a.labels, a.cohort, arm)
        if f.empty:
            raise RuntimeError(f"{arm}: evaluate() returned no rows")
        frames.append(f)
        pdice[arm] = final_pseudo_dice(a.results_root, a.dataset, a.config, arm)
        print(f"{arm}: {len(f)} cases, final pseudo-Dice {pdice[arm][0]:.4f}, losses finite {pdice[arm][1]}")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(f"{a.out_prefix}_percase.csv", index=False)

    s, winner = screen(df, pdice)
    s.to_csv(f"{a.out_prefix}_screening.csv", index=False)

    stats = compare(df, REFERENCE, ["fp_clusters", "fp_vol_mm3", "dsc", "precision", "recall"])
    stats.to_csv(f"{a.out_prefix}_stats.csv", index=False)

    json.dump({"winner": winner,
               "criteria": {"primary": "lowest mean FP clusters/scan on fold-0 validation",
                            "detection_guard_pp": 100 * DET_GUARD_PP,
                            "pseudo_dice_tolerance": PDICE_TOL,
                            "reference": REFERENCE,
                            "controls_excluded_from_selection": sorted(CONTROLS)}},
              open(f"{a.out_prefix}_decision.json", "w"), indent=2)

    cols = ["arm", "fp_per_scan", "detection_rate", "detection_delta_pp", "hc_specificity",
            "dsc_mean", "final_pseudo_dice", "pseudo_dice_rel_to_A",
            "guard_pass", "stability_pass", "is_control", "eligible"]
    print("\n==== PHASE 1 SCREENING ====\n", s[cols].to_string(index=False))
    print("\n==== PAIRED TESTS vs ARM A (Holm-corrected) ====\n", stats.to_string(index=False))
    print("\n==== ADVANCES TO PHASE 2 ====", winner if winner else "NO ELIGIBLE ARM")


if __name__ == "__main__":
    main()
