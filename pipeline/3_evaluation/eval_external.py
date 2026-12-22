#!/usr/bin/env python
"""External evaluation on IDEAS (Dataset502). Ground truth is a RESECTION CAVITY R, not a lesion.

|R| is ~13x the median Bonn lesion volume, so symmetric overlap (Dice/recall against R) is
uninformative and is deliberately NOT computed. The metric suite is asymmetric:

  * extra-resection FP clusters        P_i with P_i ∩ R = empty        <- primary OOD metric
  * containment ratio                  |P ∩ R| / |P|                   <- asymmetric precision
  * Top-1 / Top-k pinpointing          largest / most confident cluster hits R
  * brain-shift tolerance              the same, allowing surface distance <= tol mm
  * HC specificity                     fraction of controls with zero predicted clusters

R is pre-filtered to connected components >= MIN_CAVITY_MM3 (the released masks carry
1-voxel speckle: median smallest component = 1 mm3).

GEOMETRY: R must be read from the PREPROCESSED labelsTr, not from the original figshare
mask path. Predictions live on the RAS+ reoriented, co-registered T1w grid produced by
preprocess_symmetric.py; the raw figshare mask is in the original acquisition orientation,
so indexing one with the other silently compares different voxels.
"""
import argparse, os, glob
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from metrics_common import (components, cl_hits, cl_values, union_mask, load_bin,
                            surface_points, cluster_surface_distance,
                            MIN_CLUSTER_MM3, MIN_CAVITY_MM3)


def evaluate(pred_dir, label_dir, cohort_csv, arm, tol_mm=5.0, prob_dir=None):
    coh = pd.read_csv(cohort_csv).set_index("case_id")
    rows = []
    for p in sorted(glob.glob(f"{pred_dir}/*.nii.gz")):
        cid = os.path.basename(p).replace(".nii.gz", "")
        if cid not in coh.index:
            continue
        meta = coh.loc[cid]
        Praw, aff, vv = load_bin(p)
        clusters = components(Praw, vv, MIN_CLUSTER_MM3)
        P = union_mask(clusters, Praw.shape)
        r = {"arm": arm, "case_id": cid, "group": meta.group, "subtype": meta.get("subtype"),
             "scanner": meta.get("scanner"), "fl_is3D": meta.get("fl_is3D"),
             "protocol_matched": meta.get("protocol_matched"),
             "ILAE_Year1": meta.get("ILAE_Year1"),
             "n_pred_clusters": len(clusters),
             "pred_vol_mm3": float(P.sum() * vv)}

        lp = f"{label_dir}/{cid}.nii.gz"
        if meta.group != "hc" and not os.path.exists(lp):
            # Falling through to the control branch here would score a patient as a control:
            # every predicted cluster becomes an extra-resection false positive and the case
            # still appears in the results, silently inflating the primary OOD metric.
            raise FileNotFoundError(
                f"{cid}: group={meta.group} but no resection cavity at {lp}. "
                "Patient cases must have a preprocessed cavity label; refusing to score "
                "this case as a control.")
        if meta.group == "hc":
            r.update({"extra_resection_fp_clusters": len(clusters),
                      "extra_resection_fp_vol_mm3": float(P.sum() * vv),
                      "clean": bool(len(clusters) == 0)})
            rows.append(r); continue

        Rraw, raff, rvv = load_bin(lp)
        if Rraw.shape != Praw.shape:
            raise AssertionError(f"{cid}: cavity {Rraw.shape} != prediction {Praw.shape}")
        if not np.allclose(raff, aff, atol=1e-3):
            raise AssertionError(f"{cid}: cavity affine disagrees with prediction affine")
        Rc = components(Rraw, rvv, MIN_CAVITY_MM3)
        R = union_mask(Rc, Rraw.shape) if Rc else Rraw
        r["cavity_vol_mm3"] = float(R.sum() * rvv)
        r["cavity_n_cc_kept"] = len(Rc)

        hits = [cl_hits(c, R) for c in clusters]
        inside = [c for c, h in zip(clusters, hits) if h]
        outside = [c for c, h in zip(clusters, hits) if not h]
        r.update({
            "extra_resection_fp_clusters": len(outside),
            "extra_resection_fp_vol_mm3": float(sum(c["vol_mm3"] for c in outside)),
            "clusters_in_cavity": len(inside),
            "containment_ratio": float((P & R).sum() / P.sum()) if P.any() else np.nan,
            "detected_strict": bool(inside),
        })
        # brain-shift tolerance: one KD-tree on R's surface, reused for every cluster
        if outside and R.any():
            tree = cKDTree(surface_points(R, aff))
            near = [c for c in outside
                    if cluster_surface_distance(c, R, aff, ref_tree=tree) <= tol_mm]
        else:
            near = []
        r["extra_resection_fp_clusters_tol"] = len(outside) - len(near)
        r["detected_tol"] = bool(inside or near)

        if clusters:
            # clusters are returned largest-first
            r["top1_largest_hit"] = bool(hits[0])
            for k in (3, 5):
                r[f"top{k}_largest_hit"] = bool(any(hits[:k]))
            if prob_dir:   # rank by mean softmax probability instead of size
                pr = f"{prob_dir}/{cid}.npz"
                if os.path.exists(pr):
                    # nnU-Net's --npz export is written in reader (z, y, x) order, which is
                    # REVERSED relative to the nibabel array the segmentation lives on. A bare
                    # shape check cannot detect this: IDEAS volumes are (256, N, 256), so the
                    # shape is palindromic in the first and last axes and compares equal while
                    # the voxels are transposed. Verified on IDEAS_P100, where the untransposed
                    # map disagrees with nnU-Net's own segmentation and the transposed one
                    # matches it exactly.
                    prob = np.transpose(np.load(pr)["probabilities"][1], (2, 1, 0))
                    # Per-case gate: the binarised probability map must reproduce nnU-Net's
                    # own segmentation exactly, or the case is skipped and counted rather
                    # than scored on a silently misaligned array.
                    if prob.shape == Praw.shape and np.array_equal(
                            (prob >= 0.5).astype(np.uint8), (Praw > 0).astype(np.uint8)):
                        best = int(np.argmax([cl_values(c, prob).mean() for c in clusters]))
                        r["top1_prob_hit"] = bool(hits[best])
                        r["prob_gate_ok"] = True
                    else:
                        r["prob_gate_ok"] = False
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True,
                    help="PREPROCESSED labelsTr of Dataset502_IDEAS, not the raw figshare masks")
    ap.add_argument("--cohort", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--tol-mm", type=float, default=5.0)
    ap.add_argument("--prob-dir", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = evaluate(a.pred, a.labels, a.cohort, a.arm, a.tol_mm, a.prob_dir)
    out = a.out or f"external_{a.arm}.csv"
    df.to_csv(out, index=False)
    f, h = df[df.group == "fcd2"], df[df.group == "hc"]
    print(f"[{a.arm}] IDEAS  FCD II n={len(f)}  HC n={len(h)}")
    if len(f):
        print(f"  detection strict {f.detected_strict.mean()*100:.1f}% | "
              f"with {a.tol_mm:g} mm tolerance {f.detected_tol.mean()*100:.1f}%")
        print(f"  containment ratio median {f.containment_ratio.median():.3f}")
        print(f"  extra-resection FP clusters/scan {f.extra_resection_fp_clusters.mean():.2f}")
    if len(h):
        print(f"  HC specificity {h.clean.mean()*100:.1f}%  "
              f"(FP clusters/scan {h.extra_resection_fp_clusters.mean():.2f})")
    hm, fm = h[h.protocol_matched == True], f[f.protocol_matched == True]
    if len(hm) or len(fm):
        print(f"  protocol-matched (3D FLAIR): HC n={len(hm)} spec "
              f"{hm.clean.mean()*100 if len(hm) else float('nan'):.1f}% | FCD n={len(fm)} "
              f"detection {fm.detected_strict.mean()*100 if len(fm) else float('nan'):.1f}%")
    print("wrote", out)
