"""Tables added in the final revision, built from the per-case result files.

Writes, to results/supplementary_tables/:
  table_S4c_detection_subgroups.csv   exploratory detection by subgroup, both cohorts
  table_S6_acquisition.csv            MRI acquisition parameters by protocol
  table_S7_subject_level_metrics.csv     subject-level 2x2 metrics and between-cohort differences
  added_statistics.json               the few extra numbers quoted in the main text

Inputs (all in the repository):
  results/tables/default_out_of_fold.csv, results/tables/ideas_external.csv,
  config/cohort/cohort_bonn.csv, config/cohort/cohort_ideas.csv,
  results/source_data/acquisition_per_scan.csv (from extract_acquisition.py)

Run:  python supplementary_tables_s4c_s6_s7.py            (optional: --root REPO --out DIR)
Nothing is typed by hand; every value is computed here.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _common import wilson

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(HERE.parents[1]))
ap.add_argument("--out", default=str(HERE.parents[1] / "results" / "supplementary_tables"))
a = ap.parse_args()
ROOT, OUT = Path(a.root), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def newcombe(k1, n1, k2, n2):
    """Difference of two independent proportions (p1 - p2), Newcombe hybrid score interval."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def truthy(s):
    return s.astype(str) == "True"


bonn = pd.read_csv(ROOT / "results" / "tables" / "default_out_of_fold.csv")
ideas = pd.read_csv(ROOT / "results" / "tables" / "ideas_external.csv")
cb = pd.read_csv(ROOT / "config" / "cohort" / "cohort_bonn.csv")
ci = pd.read_csv(ROOT / "config" / "cohort" / "cohort_ideas.csv")

bf = bonn[bonn.group == "fcd"].merge(cb[["case_id", "vol_mm3"]], on="case_id")
bf["det"] = truthy(bf.detected)
bh = bonn[bonn.group == "hc"]
ip = ideas[ideas.group != "hc"].copy()
ip["det"] = truthy(ip.detected_strict)
ih = ideas[ideas.group == "hc"]
assert len(bf) == 85 and len(bh) == 85 and len(ip) == 33 and len(ih) == 83

# ---------------------------------------------------------------- subgroups (exploratory)
rows = []


def add(cohort, factor, frame, key, order=None, labels=None):
    g = frame.groupby(key, dropna=False, observed=True).det.agg(["sum", "count"])
    idx = order if order is not None else list(g.index)
    for s in idx:
        k, n = int(g.loc[s, "sum"]), int(g.loc[s, "count"])
        lo, hi = wilson(k, n)
        rows.append(dict(cohort=cohort, factor=factor, stratum=(labels or {}).get(s, s), detected=k, n=n,
                         proportion=k / n, wilson95_lo=lo, wilson95_hi=hi))


bf["subtype"] = bf.histopathology.fillna("not available")
add("Bonn", "Histological subtype", bf, "subtype", ["IIb", "IIa", "not available"])
edges = bf.vol_mm3.quantile([0, 1 / 3, 2 / 3, 1]).values
bf["tertile"] = pd.qcut(bf.vol_mm3, 3, labels=["smallest", "middle", "largest"])
tl = {}
for t in ["smallest", "middle", "largest"]:
    v = bf[bf.tertile == t].vol_mm3
    tl[t] = f"{t} ({v.min():,.0f}--{v.max():,.0f} mm$^3$)"
add("Bonn", "Lesion volume tertile", bf, "tertile", ["smallest", "middle", "largest"], tl)
bf["flair"] = np.where(truthy(bf.fl_is3D), "3D", "2D")
add("Bonn", "FLAIR acquisition", bf, "flair", ["3D", "2D"])

add("IDEAS", "Histological subtype", ip, "subtype", ["IIb", "IIa", "II-unspec"], {"II-unspec": "II, unspecified"})
ip["ilae"] = ip.ILAE_Year1.map(lambda v: "not available" if pd.isna(v) else f"class {int(v)}")
add("IDEAS", "ILAE outcome at 1 year", ip, "ilae", sorted(ip.ilae.unique()))
add("IDEAS", "Scanner model", ip, "scanner", ["SIGNA HDx", "DISCOVERY MR750", "SIGNA EXCITE"])
ip["flair"] = np.where(truthy(ip.fl_is3D), "3D", "2D")
add("IDEAS", "FLAIR acquisition", ip, "flair", ["3D", "2D"])
sub = pd.DataFrame(rows)
sub.to_csv(OUT / "table_S4c_detection_subgroups.csv", index=False)

# ---------------------------------------------------------------- subject-level 2x2 metrics
m = []
counts = {}
for name, tp, npat, tn, nctl in [("Bonn", int(bf.det.sum()), len(bf), int((bh.n_pred_clusters == 0).sum()), len(bh)),
                                 ("IDEAS", int(ip.det.sum()), len(ip), int((ih.n_pred_clusters == 0).sum()), len(ih))]:
    fn, fp = npat - tp, nctl - tn
    counts[name] = (tp, npat, tn, nctl)
    for metric, k, n in [("sensitivity", tp, npat), ("specificity", tn, nctl),
                         ("positive predictive value", tp, tp + fp), ("negative predictive value", tn, tn + fn),
                         ("accuracy", tp + tn, npat + nctl)]:
        lo, hi = wilson(k, n)
        m.append(dict(cohort=name, metric=metric, k=k, n=n, value=k / n, ci95_lo=lo, ci95_hi=hi, ci_method="Wilson"))
    m.append(dict(cohort=name, metric="balanced accuracy", k=np.nan, n=np.nan,
                  value=(tp / npat + tn / nctl) / 2, ci95_lo=np.nan, ci95_hi=np.nan, ci_method=""))
for metric, i, j in [("sensitivity", 0, 1), ("specificity", 2, 3)]:
    b, e = counts["Bonn"], counts["IDEAS"]
    d, lo, hi = newcombe(b[i], b[j], e[i], e[j])
    m.append(dict(cohort="Bonn minus IDEAS", metric=metric, k=np.nan, n=np.nan, value=d, ci95_lo=lo, ci95_hi=hi,
                  ci_method="Newcombe"))
met = pd.DataFrame(m)
met.to_csv(OUT / "table_S7_subject_level_metrics.csv", index=False)

# ---------------------------------------------------------------- acquisition (S6)
acq = pd.read_csv(ROOT / "results" / "source_data" / "acquisition_per_scan.csv")
vox = acq[["vox_x_mm", "vox_y_mm", "vox_z_mm"]]
acq["through_mm"] = vox.max(axis=1)
acq["inplane_mm"] = vox.min(axis=1)
acq["acquisition"] = acq.MRAcquisitionType.where(acq.MRAcquisitionType.notna(),
                                                 np.where(acq.through_mm <= 1.5, "3D", "2D"))
acq["patient"] = acq.group != "hc"


def rng(s, scale=1.0, d=2):
    s = s.dropna() * scale
    if s.empty:
        return "not in release"
    lo, hi = s.min(), s.max()
    f = lambda v: f"{v:.{d}f}".rstrip("0").rstrip(".") if d else f"{v:.0f}"
    return f(lo) if abs(hi - lo) < 10 ** (-d) / 2 else f"{f(lo)}--{f(hi)}"


out = []
key = ["cohort", "modality", "ManufacturersModelName", "acquisition"]
for k, g in acq.groupby(key, sort=False):
    out.append(dict(cohort=k[0], modality=k[1], scanner=k[2], acquisition=k[3],
                    n_patients=int(g.patient.sum()), n_controls=int((~g.patient).sum()),
                    inplane_voxel_mm=rng(g.inplane_mm), through_plane_voxel_mm=rng(g.through_mm),
                    slice_thickness_mm=rng(g.SliceThickness), TR_ms=rng(g.RepetitionTime, 1000, 0),
                    TE_ms=rng(g.EchoTime, 1000, 2), TI_ms=rng(g.InversionTime, 1000, 0),
                    flip_angle_deg=rng(g.FlipAngle, 1, 0)))
s6 = pd.DataFrame(out)
s6["o"] = s6.cohort.map({"Bonn": 0, "IDEAS": 1}) * 10 + s6.modality.map({"T1w": 0, "FLAIR": 1})
s6 = s6.sort_values(["o", "scanner", "acquisition"], ascending=[True, True, False]).drop(columns="o")
assert s6.n_patients.sum() == 2 * (85 + 33) and s6.n_controls.sum() == 2 * (85 + 83)
s6.to_csv(OUT / "table_S6_acquisition.csv", index=False)

# ---------------------------------------------------------------- extra numbers for the main text
fl = acq[acq.modality == "FLAIR"]
extra = {
    "volume_missed_vs_detected_mannwhitney_p": float(stats.mannwhitneyu(bf[~bf.det].vol_mm3, bf[bf.det].vol_mm3,
                                                                       alternative="two-sided").pvalue),
    "volume_median_missed_mm3": float(bf[~bf.det].vol_mm3.median()),
    "volume_median_detected_mm3": float(bf[bf.det].vol_mm3.median()),
    "tertile_edges_mm3": [float(v) for v in edges],
    "subtype_IIb_vs_IIa_fisher_p_bonn": float(stats.fisher_exact([[28, 6], [8, 8]])[1]) if False else None,
    "bonn_flair_3d_isotropic_1mm": int(((fl.cohort == "Bonn") & (fl.acquisition == "3D")).sum()),
    "bonn_flair_2d": int(((fl.cohort == "Bonn") & (fl.acquisition == "2D")).sum()),
    "ideas_patient_flair_2d": int(((fl.cohort == "IDEAS") & fl.patient & (fl.acquisition == "2D")).sum()),
    "ideas_patient_flair_2d_slice_mm": rng(fl[(fl.cohort == "IDEAS") & fl.patient & (fl.acquisition == "2D")].SliceThickness),
    "bonn_flair_2d_slice_mm": rng(fl[(fl.cohort == "Bonn") & (fl.acquisition == "2D")].SliceThickness),
    "bonn_patients_with_fp_cluster": int((bf.fp_clusters > 0).sum()),
}
k = {r.stratum: (r.detected, r.n) for r in sub[(sub.cohort == "Bonn") & (sub.factor == "Histological subtype")].itertuples()}
extra["subtype_IIb_vs_IIa_fisher_p_bonn"] = float(stats.fisher_exact(
    [[k["IIb"][0], k["IIb"][1] - k["IIb"][0]], [k["IIa"][0], k["IIa"][1] - k["IIa"][0]]])[1])
(OUT / "added_statistics.json").write_text(json.dumps(extra, indent=2))

pd.set_option("display.width", 250)
print(sub.round(3).to_string(index=False))
print(met.round(3).to_string(index=False))
print(s6.to_string(index=False))
print(json.dumps(extra, indent=2))
