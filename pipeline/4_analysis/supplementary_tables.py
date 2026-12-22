"""Source tables of Supplementary Tables S1 to S5 (results/supplementary_tables/table_S*.csv).

S1  SHA-256 of the frozen files and protocol documents     config/frozen/ (protocol rows: stored checksums)
S2  epoch-length comparison (250, 500, 1,000 epochs)       results/tables/epoch_length/ladder_final_{summary,tests}.csv
S3  all 30 training runs                                   training_curves_all_runs.csv, results/runs/*/summary.json
S4a detection and specificity by scanner (Bonn)            results/tables/default_out_of_fold.csv
S4b detection by clinical MRI diagnosis (Bonn)             results/tables/default_out_of_fold.csv, cohort_bonn.csv
S5a Phase 1 screening endpoint                             results/tables/froc/phase1_froc_summary.csv, phase1_froc_bootstrap.json
S5b Phase 1 paired tests                                   results/tables/phase1_fold0_{default,tsallis_q1.0,tsallis_q1.5}.csv, results/tables/posthoc_fold0_tsallis_q0.3_balanced.csv

Written for the public release. Counts, proportions, Wilson intervals, Wilcoxon tests and the S1, S2,
S3 and S5a tables are deterministic; the bootstrap intervals in S4b and S5b depend on the resampling
seed and are reproduced to within resampling error (see pipeline/4_analysis/README.md).
Run supplementary_tables_s4c_s6_s7.py and make_supplementary_information.py afterwards to typeset the supplement.
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from _common import parser, wilson

ap = parser(__doc__)
ap.add_argument("--seed", type=int, default=0, help="seed for the bootstrap intervals of S4b and S5b")
a = ap.parse_args()
R = a.root
out = a.out or R / "results/supplementary_tables"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
tb = lambda s: s.astype(str) == "True"

# ---------------------------------------------------------------- S1
docs = [("config/frozen/splits_final.json", "Frozen 5-fold split"),
        ("config/frozen/nnUNetPlans.json", "Frozen network plan"),
        ("protocol/selection_rule_phase1.md", "Revised Phase 1 screening rule (FROC endpoint)"),
        ("protocol/amendment_1_primary_endpoint.md", "Amendment 1: Phase 2 primary endpoint and power"),
        ("protocol/amendment_2_finalist_rule.md", "Amendment 2: only q < 1 arms may advance"),
        ("protocol/amendment_approval_record.md", "Approval record for both amendments and post hoc plan"),
        ("protocol/stratification_rule_mri_diagnosis.md", "Rule for the MRI-diagnosis stratification")]
# The protocol documents are not in the public repository (README.md summarises them); where a
# document is absent, its checksum is taken from the stored table.
stored = pd.read_csv(R / "results/supplementary_tables/table_S1_protocol_hashes.csv").set_index("file").sha256
sha = lambda p: (hashlib.sha256((R / p).read_bytes()).hexdigest() if (R / p).exists() or not p.startswith("protocol/")
                 else stored[p.split("/")[-1]])
pd.DataFrame([dict(file=p.split("/")[-1], content=c, sha256=sha(p)) for p, c in docs]).to_csv(out / "table_S1_protocol_hashes.csv", index=False)

# ---------------------------------------------------------------- S2
s = pd.read_csv(R / "results/tables/epoch_length/ladder_final_summary.csv")
t = pd.read_csv(R / "results/tables/epoch_length/ladder_final_tests.csv").rename(columns={"candidate": "arm"})
s["epochs"] = s.arm.map(lambda x: int(re.search(r"_(\d+)epochs", x).group(1)) if "epochs" in x else 1000)
s2 = s.merge(t[["arm", "fp_margin_abs", "p_tost_equivalence", "fp_equivalent", "detection_delta_pp", "passes"]],
             on="arm", how="left").sort_values("epochs")
cols = ["arm", "epochs", "n_cases", "n_fcd", "n_hc", "fp_per_scan", "fp_per_scan_fcd", "fp_per_scan_hc", "fp_vol_mm3_mean",
        "detection_rate", "detection_ci_lo", "detection_ci_hi", "hc_specificity", "hc_specificity_ci_lo",
        "hc_specificity_ci_hi", "dsc_mean", "dsc_median", "fp_margin_abs", "p_tost_equivalence", "fp_equivalent",
        "detection_delta_pp", "passes"]
s2[cols].to_csv(out / "table_S2_epoch_length.csv", index=False)

# ---------------------------------------------------------------- S3
cv = pd.read_csv(R / "results/source_data/training_curves_all_runs.csv")
rows = []
for run, g in cv.groupby("run", sort=True):
    g = g.sort_values("epoch")
    nz = g[g.validation_pseudo_dice > 0]
    q = re.search(r"_q(\d\d)", run)
    loss = f"Tsallis q={int(q.group(1)) / 10:.1f}" if q else "default (Dice + cross-entropy)"
    seed = re.search(r"_s(\d+)", run)
    fold = re.search(r"_f(\d)$", run)
    final = json.load(open(R / "results/runs" / run / "summary.json"))["foreground_mean"]["Dice"]
    last20 = bool((g.validation_pseudo_dice.tail(20) > 0).all())
    rows.append(dict(run=run, loss=loss, sampler="balanced" if "Bal" in run else "standard",
                     fold=int(fold.group(1)) if fold else 0, epochs=len(g),
                     seed=seed.group(1) if seed else "not fixed",
                     first_nonzero_epoch=nz.epoch.min() if len(nz) else np.nan,
                     last_nonzero_epoch=nz.epoch.max() if len(nz) else np.nan, n_nonzero_epochs=len(nz),
                     max_epoch_validation_dice=g.validation_pseudo_dice.max(), nonzero_in_final_20_epochs=last20,
                     final_validation_dice_nnunet=round(final, 4), sustained=last20 and final > 0))
pd.DataFrame(rows).to_csv(out / "table_S3_all_training_runs.csv", index=False)

# ---------------------------------------------------------------- S4a, S4b
oof = pd.read_csv(R / "results/tables/default_out_of_fold.csv")
coh = pd.read_csv(R / "config/cohort/cohort_bonn.csv")
f = oof[oof.group == "fcd"].assign(det=lambda d: tb(d.detected))
h = oof[oof.group == "hc"]
rows = []
for sc, g in f.groupby("scanner"):
    k, n = int(g.det.sum()), len(g)
    lo, hi = wilson(k, n)
    rows.append(dict(group="fcd", scanner=sc, endpoint="lesion detection", k=k, n=n, proportion=k / n, wilson95_lo=lo,
                     wilson95_hi=hi, fp_clusters_total=int(g.fp_clusters.sum()), fp_clusters_per_scan=g.fp_clusters.sum() / n))
for sc, g in h.groupby("scanner"):
    k, n = int((g.n_pred_clusters == 0).sum()), len(g)
    lo, hi = wilson(k, n)
    rows.append(dict(group="hc", scanner=sc, endpoint="control specificity (no predicted cluster)", k=k, n=n,
                     proportion=k / n, wilson95_lo=lo, wilson95_hi=hi, fp_clusters_total=int(g.fp_clusters.sum()),
                     fp_clusters_per_scan=g.fp_clusters.sum() / n))
pd.DataFrame(rows).to_csv(out / "table_S4a_detection_by_scanner.csv", index=False)


def boot(x, fn, n=2000):
    x = np.asarray(x, float)
    v = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


m = f.merge(coh[["case_id", "mri_diagnosis"]], on="case_id")
rows = []
for st in ["suspicion", "none", "other"]:
    g = m[m.mri_diagnosis == st]
    n, k = len(g), int(g.det.sum())
    dlo, dhi = boot(g.det.astype(float), np.mean)
    mlo, mhi = boot(g.dsc, np.median)
    rows.append(dict(stratum=st, n=n, detected=k, detection_rate=round(k / n, 4), det_ci_lo=round(dlo, 4),
                     det_ci_hi=round(dhi, 4), median_dice=round(g.dsc.median(), 4), dice_ci_lo=round(mlo, 4),
                     dice_ci_hi=round(mhi, 4), exact_zero_dsc=int((g.dsc == 0).sum())))
pd.DataFrame(rows).to_csv(out / "table_S4b_detection_by_mri_diagnosis.csv", index=False)

# ---------------------------------------------------------------- S5a
sm = pd.read_csv(R / "results/tables/froc/phase1_froc_summary.csv")
bt = json.load(open(R / "results/tables/froc/phase1_froc_bootstrap.json"))
for key in ["d_sens_at_1fp", "d_pauc"]:
    for part in ["point", "lo95", "hi95"]:
        sm[f"{key}_{part}"] = sm.arm.map(lambda x: bt.get(x, {}).get(key, {}).get(part, np.nan))
sm.to_csv(out / "table_S5a_phase1_screening_endpoint.csv", index=False)

# ---------------------------------------------------------------- S5b
A = pd.read_csv(R / "results/tables/phase1_fold0_default.csv").set_index("case_id")
arms = [("Tsallis q=1.0", "results/tables/phase1_fold0_tsallis_q1.0.csv", "pre-specified trainable arms"),
        ("Tsallis q=1.5", "results/tables/phase1_fold0_tsallis_q1.5.csv", "pre-specified trainable arms"),
        ("Tsallis q=0.3 + balanced sampler (post hoc)", "results/tables/posthoc_fold0_tsallis_q0.3_balanced.csv", "post hoc")]
rows = []
for metric in ["fp_clusters", "fp_vol_mm3", "dsc", "precision", "recall"]:
    for name, path, fam in arms:
        X = pd.read_csv(R / path).set_index("case_id").loc[A.index]
        idx = A.index if metric.startswith("fp") else A.index[A.group == "fcd"]
        b, x = A.loc[idx, metric], X.loc[idx, metric]
        ok = b.notna() & x.notna()
        b, x = b[ok].astype(float).values, x[ok].astype(float).values
        d = x - b
        nz = d[d != 0]
        w = stats.wilcoxon(x, b) if len(nz) else None
        rb = (np.sum(stats.rankdata(np.abs(nz))[nz > 0]) - np.sum(stats.rankdata(np.abs(nz))[nz < 0])) / \
            np.sum(stats.rankdata(np.abs(nz))) if len(nz) else np.nan
        method = "BCa"
        try:
            ci = stats.bootstrap((d,), np.median, n_resamples=10000, method="BCa", random_state=rng).confidence_interval
            lo, hi = ci.low, ci.high
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError
        except Exception:
            method = "percentile"
            ci = stats.bootstrap((d,), np.median, n_resamples=10000, method="percentile", random_state=rng).confidence_interval
            lo, hi = ci.low, ci.high
        rows.append(dict(metric=metric, arm=name, family=fam, n_pairs=len(d), n_differing=len(nz),
                         median_baseline=np.median(b), median_arm=np.median(x), mean_baseline=b.mean(), mean_arm=x.mean(),
                         median_diff=np.median(d), ci95_lo=lo, ci95_hi=hi, ci_method=method,
                         wilcoxon_W=w.statistic if w else np.nan, rank_biserial=rb, p_raw=w.pvalue if w else np.nan))
s5 = pd.DataFrame(rows)
s5["p_holm"] = np.nan
for metric, g in s5[s5.family != "post hoc"].groupby("metric"):
    p = g.p_raw.values
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    s5.loc[g.index[order], "p_holm"] = adj
s5.loc[s5.family == "post hoc", "p_holm"] = s5.loc[s5.family == "post hoc", "p_raw"]
s5.to_csv(out / "table_S5b_phase1_paired_tests.csv", index=False)
print("wrote S1, S2, S3, S4a, S4b, S5a, S5b ->", out)
