#!/usr/bin/env python
"""Phase 1 FROC selection — implements the revised screening rule (README.md, "Protocol in brief").

Consumes the per-scan/per-threshold tables written by froc_sweep.py (one per arm) and
emits, per arm: SENS@1.0, pAUC(0.1-4.0), truncation flags, guard outcomes, and bootstrap
intervals for the difference against the baseline arm.
"""
import argparse, json
import numpy as np, pandas as pd

X_LO, X_HI = 0.1, 4.0
TARGET_FP = 1.0
PATIENT_GROUPS = ("fcd", "fcd2")
BOOT_B = 2000
BOOT_SEED = 20261204


def curve(df):
    """(x, y) FROC points from a per-scan/per-threshold frame, sorted by increasing x."""
    pts = []
    for t, g in df.groupby("threshold"):
        pat = g[g.group.isin(PATIENT_GROUPS) & g.has_reference]
        if not len(pat):
            continue
        pts.append((float(g.fp_clusters.mean()), float(pat.detected.mean()), float(t)))
    pts.sort(key=lambda r: (r[0], r[1]))
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    return x, y


def sens_at(x, y, target=TARGET_FP):
    """Sensitivity at a given mean-FP/scan, linear in x. Returns (value, flag)."""
    if x.max() < target:
        return float(y[np.argmax(x)]), "curve_truncated_right"
    if x.min() > target:
        return float(y[np.argmin(x)]), "curve_truncated_left"
    return float(np.interp(target, x, y)), ""


def pauc(x, y, lo=X_LO, hi=X_HI):
    """Normalised partial area under y(x) on [lo, hi], horizontal extension at both ends."""
    gx = np.unique(np.concatenate([x[(x >= lo) & (x <= hi)], [lo, hi]]))
    gy = np.interp(gx, x, y, left=y[np.argmin(x)], right=y[np.argmax(x)])
    return float(np.trapezoid(gy, gx) / (hi - lo))


def summarise(df):
    x, y = curve(df)
    s, flag = sens_at(x, y)
    return {"sens_at_1fp": s, "flag": flag, "pauc_0.1_4.0": pauc(x, y),
            "n_thresholds": len(x), "min_fp_per_scan": float(x.min()),
            "max_fp_per_scan": float(x.max())}


def bootstrap(df_arm, df_base, b=BOOT_B, seed=BOOT_SEED):
    """Paired bootstrap over scans; the same resampled case list is used for both arms."""
    cases = np.array(sorted(df_base.case_id.unique()))
    a = {c: g for c, g in df_arm.groupby("case_id")}
    o = {c: g for c, g in df_base.groupby("case_id")}
    rng = np.random.default_rng(seed)
    ds, dp = [], []
    for _ in range(b):
        pick = rng.choice(cases, size=len(cases), replace=True)
        ra = pd.concat([a[c] for c in pick if c in a], ignore_index=True)
        rb = pd.concat([o[c] for c in pick if c in o], ignore_index=True)
        try:
            xa, ya = curve(ra); xb, yb = curve(rb)
            ds.append(sens_at(xa, ya)[0] - sens_at(xb, yb)[0])
            dp.append(pauc(xa, ya) - pauc(xb, yb))
        except (ValueError, IndexError):
            continue
    f = lambda v: {"point": float(np.mean(v)), "lo95": float(np.percentile(v, 2.5)),
                   "hi95": float(np.percentile(v, 97.5)), "n_boot": len(v)}
    return {"d_sens_at_1fp": f(ds), "d_pauc": f(dp)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="froc_raw_bonn_<arm>.csv files")
    ap.add_argument("--baseline", default="nnUNetTrainer")
    ap.add_argument("--guards", required=True, help="json: {arm: {det05, n_pat, best_ema, nan_inf}}")
    ap.add_argument("--out-prefix", default="phase1_froc")
    a = ap.parse_args()

    raw = pd.concat([pd.read_csv(f) for f in a.raw], ignore_index=True)
    guards = json.load(open(a.guards))
    base_det = guards[a.baseline]["det05"] / guards[a.baseline]["n_pat"]
    base_ema = guards[a.baseline]["best_ema"]

    rows = []
    for arm, g in raw.groupby("arm"):
        r = {"arm": arm}; r.update(summarise(g))
        gd = guards.get(arm, {})
        det = gd.get("det05", np.nan) / gd.get("n_pat", np.nan)
        r["det_at_0.5"] = det
        r["G1_sensitivity"] = bool(det >= base_det - 0.05)
        r["G2_stability"] = bool((not gd.get("nan_inf", True))
                                 and gd.get("best_ema", 0) >= 0.9 * base_ema)
        rows.append(r)
    summary = pd.DataFrame(rows).sort_values("arm")

    boots = {}
    base_raw = raw[raw.arm == a.baseline]
    for arm, g in raw.groupby("arm"):
        if arm == a.baseline:
            continue
        boots[arm] = bootstrap(g, base_raw)

    summary.to_csv(f"{a.out_prefix}_summary.csv", index=False)
    json.dump(boots, open(f"{a.out_prefix}_bootstrap.json", "w"), indent=2)

    elig = summary[(summary.arm != a.baseline) & summary.G1_sensitivity & summary.G2_stability]
    pool, waived = elig, False
    if not len(pool):
        pool = summary[(summary.arm != a.baseline) & summary.G2_stability]
        waived = True
    dec = {"finalist": None, "G1_waived": waived}
    if len(pool):
        fp05 = {arm: float(g[g.threshold == 0.5].fp_clusters.mean()) for arm, g in raw.groupby("arm")}
        pool = pool.assign(fp05=pool.arm.map(fp05))
        pool = pool.sort_values(["sens_at_1fp", "pauc_0.1_4.0", "fp05"],
                                ascending=[False, False, True])
        dec["finalist"] = str(pool.iloc[0].arm)
    dec["ranking"] = list(pool.arm) if len(pool) else []
    json.dump(dec, open(f"{a.out_prefix}_decision.json", "w"), indent=2)
    print(summary.to_string(index=False))
    print(json.dumps(dec, indent=2))
