#!/usr/bin/env python
"""Internal evaluation on aggregated 5-fold OOF predictions (Dataset501_BonnFCD).

One row per subject per arm -> every manuscript number is regenerable from this table.
Healthy controls are included: they contribute specificity and FP burden, never Dice.

The fold each subject was held out in is read from the frozen splits_final.json rather than
assumed, so OOF provenance is explicit in the table.
"""
import argparse, json, os, glob
import numpy as np, pandas as pd
from metrics_common import (components, cl_hits, union_mask, dice, hd95, nsd,
                            load_bin, MIN_CLUSTER_MM3)


def fold_map(splits_path):
    if not splits_path or not os.path.exists(splits_path):
        return {}
    s = json.load(open(splits_path))
    return {cid: k for k, f in enumerate(s) for cid in f["val"]}


def evaluate(pred_dir, label_dir, cohort_csv, arm, splits_path=None):
    coh = pd.read_csv(cohort_csv).set_index("case_id")
    folds = fold_map(splits_path)
    rows = []
    for p in sorted(glob.glob(f"{pred_dir}/*.nii.gz")):
        cid = os.path.basename(p).replace(".nii.gz", "")
        if cid not in coh.index:
            continue
        meta = coh.loc[cid]
        Praw, aff, vv = load_bin(p)
        clusters = components(Praw, vv, MIN_CLUSTER_MM3)
        P = union_mask(clusters, Praw.shape)

        r = {"arm": arm, "case_id": cid, "group": meta.group,
             "fold": folds.get(cid, np.nan),
             "scanner": meta.get("scanner"), "fl_is3D": meta.get("fl_is3D"),
             "official_test": meta.get("official_test"),
             "histopathology": meta.get("histopathology"),
             "histo_confirmed": meta.get("histo_confirmed"),
             "latest_outcome": meta.get("latest_outcome"),
             "n_pred_clusters": len(clusters),
             "pred_vol_mm3": float(P.sum() * vv)}

        lp = f"{label_dir}/{cid}.nii.gz"
        G = None
        if os.path.exists(lp):
            G, _, _ = load_bin(lp)

        if meta.group == "fcd" and G is not None and G.any():
            tp = int((P & G).sum())
            hits = [cl_hits(c, G) for c in clusters]
            r.update({
                "gt_vol_mm3": float(G.sum() * vv),
                "dsc": dice(P, G),
                "precision": float(tp / P.sum()) if P.any() else np.nan,
                "recall": float(tp / G.sum()),
                "hd95_mm": hd95(P, G, aff),
                "nsd_2mm": nsd(P, G, aff, tau=2.0),
                "tp_clusters": int(sum(hits)),
                "fp_clusters": int(len(clusters) - sum(hits)),
                "fp_vol_mm3": float(sum(c["vol_mm3"] for c, h in zip(clusters, hits) if not h)),
                "detected": bool(any(hits)),
                # clusters are returned largest-first, so index 0 is the Top-1 candidate
                "top1_hit": bool(hits[0]) if clusters else False,
            })
        else:
            # control (or any lesion-free scan): every predicted cluster is a false positive
            r.update({"fp_clusters": len(clusters), "tp_clusters": 0,
                      "fp_vol_mm3": float(P.sum() * vv),
                      "clean": bool(len(clusters) == 0)})
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = evaluate(a.pred, a.labels, a.cohort, a.arm, a.splits)
    out = a.out or f"internal_{a.arm}.csv"
    df.to_csv(out, index=False)
    f, h = df[df.group == "fcd"], df[df.group == "hc"]
    print(f"[{a.arm}] n={len(df)}  FCD={len(f)}  HC={len(h)}")
    if len(f):
        print(f"  DSC median {f.dsc.median():.3f} | detection {f.detected.mean()*100:.1f}% "
              f"| FP clusters/scan FCD {f.fp_clusters.mean():.2f}")
    if len(h):
        print(f"  HC FP clusters/scan {h.fp_clusters.mean():.2f} | "
              f"specificity (zero clusters) {h.clean.mean()*100:.1f}%")
        # Scanner confound: every Bonn HC is TrioTim while 43/85 FCD are the older Trio, so the
        # only confound-free specificity contrast restricts BOTH arms of it to TrioTim.
        fm = f[f.scanner == "TrioTim"]
        print(f"  TrioTim-matched: FCD n={len(fm)} detection "
              f"{fm.detected.mean()*100 if len(fm) else float('nan'):.1f}% vs HC n={len(h)} "
              f"specificity {h.clean.mean()*100:.1f}%")
    print("wrote", out)
