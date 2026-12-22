#!/usr/bin/env python
"""Bonn fold-0 FROC sweep from nnU-Net validation probability maps.

Reuses metrics_common primitives and the froc_sweep row schema. Adds the orientation
reconciliation the saved npz requires: nnU-Net exports probabilities in its internal
(z, y, x) reader order while nibabel returns (x, y, z), so the arrays must be transposed
before any component touches a reference. The transpose is not assumed -- every case is
gated by requiring the binarised probability map to reproduce, voxel for voxel, the
segmentation nnU-Net itself wrote next to the npz.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, nibabel as nib
from metrics_common import components, cl_hits, load_bin
from froc_sweep import load_prob, froc_points

GRID = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15,
        0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def orient(prob, ref_shape, cid):
    if prob.shape == ref_shape:
        return prob, "identity"
    t = np.ascontiguousarray(np.transpose(prob, (2, 1, 0)))
    if t.shape == ref_shape:
        return t, "reverse"
    raise AssertionError(f"{cid}: prob {prob.shape} cannot be matched to reference {ref_shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    coh = pd.read_csv(a.cohort).set_index("case_id")
    rows, gate = [], []
    for p in sorted(glob.glob(f"{a.prob_dir}/*.npz")):
        cid = os.path.basename(p)[:-4]
        if cid not in coh.index:
            continue
        t0 = time.time()
        R, _, vv = load_bin(f"{a.labels}/{cid}.nii.gz")
        prob, how = orient(load_prob(p), R.shape, cid)

        # correctness gate: binarised probability must equal nnU-Net's own segmentation
        segp = p[:-4] + ".nii.gz"
        mism = -1
        if os.path.exists(segp):
            seg = np.asanyarray(nib.load(segp).dataobj) > 0
            mism = int((( prob > 0.5) != seg).sum())
        gate.append({"case_id": cid, "orient": how, "mismatch_vox": mism,
                     "ref_vox": int(R.sum())})

        ref = R if R.any() else None
        for t in GRID:
            cls = components(prob >= t, vv, 0.0)
            hits = [cl_hits(c, ref) for c in cls] if ref is not None else [False] * len(cls)
            rows.append({"arm": a.arm, "dataset": "bonn", "case_id": cid,
                         "group": coh.loc[cid].group, "threshold": float(t),
                         "n_clusters": len(cls), "detected": bool(any(hits)),
                         "fp_clusters": int(len(cls) - sum(hits)),
                         "fp_vol_mm3": float(sum(c["vol_mm3"] for c, h in zip(cls, hits) if not h)),
                         "has_reference": ref is not None})
        print(f"  {cid} {how} mism={mism} {time.time()-t0:.1f}s", flush=True)

    g = pd.DataFrame(gate)
    g.to_csv(a.out.replace(".csv", "_gate.csv"), index=False)
    bad = g[g.mismatch_vox != 0]
    print(f"GATE arm={a.arm} cases={len(g)} orient={sorted(g.orient.unique())} "
          f"failing={len(bad)}", flush=True)
    if len(bad):
        print(bad.to_string(index=False), flush=True)
        sys.exit(2)

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    pts = froc_points(df)
    pts.to_csv(a.out.replace("froc_raw", "froc_points"), index=False)
    print("wrote", a.out, len(df), "rows", flush=True)


if __name__ == "__main__":
    main()
