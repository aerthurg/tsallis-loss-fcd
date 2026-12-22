#!/usr/bin/env python
"""Threshold sweep producing FROC points from saved nnU-Net softmax probabilities.

Detection sensitivity vs mean false positives per scan, swept over the probability
threshold. This is the evidence that an arm genuinely separates lesion from background
rather than merely shrinking its predictions: a loss that only shrinks output traces the
SAME FROC curve as the baseline, just at a different operating point, whereas a loss that
improves separability traces a curve above it.

Reference semantics follow the dataset:
  bonn  - reference is the manual lesion L; FP = clusters not touching L
  ideas - reference is the resection cavity R; FP = EXTRA-RESECTION clusters (not touching R)
  controls in either cohort - no reference; every predicted cluster is a FP
"""
import argparse, os, glob
import numpy as np, pandas as pd
from metrics_common import components, cl_hits, union_mask, load_bin, MIN_CAVITY_MM3

DEFAULT_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                      0.60, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99]


def load_prob(npz_path):
    """Lesion-channel probability map from an nnU-Net --save_probabilities npz.

    nnU-Net writes np.savez_compressed(..., probabilities=arr) with arr of shape
    (n_classes, *spatial). Indexing [1] on anything else would silently return a
    spatial SLICE that still looks like a valid map, so the layout is asserted.
    """
    with np.load(npz_path) as z:
        key = "probabilities" if "probabilities" in z else z.files[0]
        p = z[key]
    if p.ndim != 4 or p.shape[0] != 2:
        raise AssertionError(
            f"{os.path.basename(npz_path)}: expected (2, X, Y, Z) class-first probabilities, "
            f"got {p.shape}. Indexing channel 1 on this array would return a slice, not the "
            "lesion map.")
    return np.asarray(p[1], dtype=np.float32)      # channel 1 = lesion


def sweep(prob_dir, label_dir, cohort_csv, arm, dataset, thresholds, min_cluster_mm3=0.0):
    coh = pd.read_csv(cohort_csv).set_index("case_id")
    rows = []
    for p in sorted(glob.glob(f"{prob_dir}/*.npz")):
        cid = os.path.basename(p).replace(".npz", "")
        if cid not in coh.index:
            continue
        meta = coh.loc[cid]
        prob = load_prob(p)

        lp = f"{label_dir}/{cid}.nii.gz"
        ref, vv = None, None
        if os.path.exists(lp):
            R, _, vv = load_bin(lp)
            if R.any():
                if dataset == "ideas":
                    Rc = components(R, vv, MIN_CAVITY_MM3)
                    R = union_mask(Rc, R.shape) if Rc else R
                ref = R
        if vv is None:   # control with no label file: take voxel volume from any label
            anyl = sorted(glob.glob(f"{label_dir}/*.nii.gz"))
            vv = load_bin(anyl[0])[2] if anyl else 1.0
        if ref is not None and prob.shape != ref.shape:
            raise AssertionError(f"{cid}: prob {prob.shape} != reference {ref.shape}")

        for t in thresholds:
            cls = components(prob >= t, vv, min_cluster_mm3)
            if ref is None:
                hits = [False] * len(cls)
            else:
                hits = [cl_hits(c, ref) for c in cls]
            rows.append({
                "arm": arm, "dataset": dataset, "case_id": cid, "group": meta.group,
                "threshold": float(t),
                "n_clusters": len(cls),
                "detected": bool(any(hits)),
                "fp_clusters": int(len(cls) - sum(hits)),
                "fp_vol_mm3": float(sum(c["vol_mm3"] for c, h in zip(cls, hits) if not h)),
                "has_reference": ref is not None,
            })
        print(f"  swept {cid} ({len(thresholds)} thresholds)", flush=True)
    return pd.DataFrame(rows)


def froc_points(df, patient_groups=("fcd", "fcd2")):
    """Sensitivity over reference-bearing patients vs mean FP/scan over ALL scans."""
    out = []
    for (arm, t), g in df.groupby(["arm", "threshold"]):
        pat = g[g.group.isin(patient_groups) & g.has_reference]
        out.append({"arm": arm, "threshold": t,
                    "n_patients": len(pat),
                    "sensitivity": float(pat.detected.mean()) if len(pat) else np.nan,
                    "mean_fp_per_scan": float(g.fp_clusters.mean()),
                    "mean_fp_per_patient_scan": float(pat.fp_clusters.mean()) if len(pat) else np.nan,
                    "mean_fp_per_control": float(g[g.group == "hc"].fp_clusters.mean())
                                           if (g.group == "hc").any() else np.nan})
    return pd.DataFrame(out).sort_values(["arm", "threshold"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dataset", choices=["bonn", "ideas"], required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--min-cluster-mm3", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = sweep(a.prob_dir, a.labels, a.cohort, a.arm, a.dataset,
               a.thresholds, a.min_cluster_mm3)
    out = a.out or f"froc_raw_{a.dataset}_{a.arm}.csv"
    df.to_csv(out, index=False)
    pts = froc_points(df)
    pts.to_csv(out.replace("froc_raw", "froc_points"), index=False)
    print(pts.to_string(index=False))
    print("wrote", out, "and", out.replace("froc_raw", "froc_points"))
