#!/usr/bin/env python
"""Final FROC sweeps for the manuscript: Bonn pooled 5-fold OOF, and IDEAS external.

Detection sensitivity against mean false positives per scan, swept over the softmax
threshold. Reference semantics follow the dataset:
  bonn  - reference is the manual lesion L; FP = predicted clusters not touching L
  ideas - reference is the resection cavity R; FP = EXTRA-RESECTION clusters
  controls in either cohort - no reference; every predicted cluster is a false positive

ORIENTATION. nnU-Net writes --save_probabilities arrays in its internal reader (z,y,x)
order, reversed relative to the nibabel grid. Orientation is therefore resolved per case
by VOXEL AGREEMENT with the segmentation nnU-Net itself wrote next to the npz, never by
array shape: IDEAS volumes are (256, N, 256), palindromic in the first and last axes, so
a shape test compares equal while the voxels are transposed. A case whose binarised
probability map matches neither orientation aborts the run.
"""
import argparse, glob, os, sys, time
import numpy as np, pandas as pd, nibabel as nib
from multiprocessing import Pool
from metrics_common import components, cl_hits, union_mask, load_bin, MIN_CAVITY_MM3
from froc_sweep import froc_points, load_prob

GRID = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15,
        0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def resolve_orientation(prob, seg, cid):
    """Pick identity or (2,1,0) transpose by voxel agreement with nnU-Net's segmentation.

    An EMPTY segmentation makes the gate uninformative: both orientations binarise to all
    background at 0.5 and so both agree perfectly, while the sweep's lower thresholds do
    depend on the choice. nnU-Net writes probabilities in reversed (z,y,x) reader order,
    so the transpose is the documented convention and is taken as the tie-break; it is
    also what every case in this study with a non-empty segmentation resolves to. Cluster
    counts and volumes are invariant under an axis permutation, so for a control with no
    reference nothing downstream changes either way -- only a patient's hit against the
    cavity does.
    """
    rev = np.ascontiguousarray(np.transpose(prob, (2, 1, 0)))
    if not seg.any():
        if rev.shape == seg.shape:
            return "reverse_default_empty", rev, 0
        if prob.shape == seg.shape:
            return "identity_only_shape_empty", prob, 0
        raise AssertionError(f"{cid}: prob {prob.shape} matches neither orientation of {seg.shape}")

    best = None
    for name, arr in (("identity", prob), ("reverse", np.ascontiguousarray(np.transpose(prob, (2, 1, 0))))):
        if arr.shape != seg.shape:
            continue
        mism = int(((arr > 0.5) != seg).sum())
        if best is None or mism < best[2]:
            best = (name, arr, mism)
        if mism == 0:
            return name, arr, 0
    if best is None:
        raise AssertionError(f"{cid}: prob {prob.shape} matches neither orientation of seg {seg.shape}")
    raise AssertionError(f"{cid}: no orientation reproduces nnU-Net's segmentation "
                         f"(best {best[0]}, {best[2]} mismatched voxels)")


def one_case(args):
    npz, label_dir, dataset, group, arm = args
    cid = os.path.basename(npz)[:-4]
    t0 = time.time()
    segp = npz[:-4] + ".nii.gz"
    if not os.path.exists(segp):
        raise AssertionError(f"{cid}: no segmentation beside the npz; the gate cannot be applied")
    seg = np.asanyarray(nib.load(segp).dataobj) > 0
    how, prob, mism = resolve_orientation(load_prob(npz), seg, cid)

    lp = os.path.join(label_dir, cid + ".nii.gz")
    ref, vv = None, None
    if os.path.exists(lp):
        R, _, vv = load_bin(lp)
        if R.any():
            if dataset == "ideas":
                Rc = components(R, vv, MIN_CAVITY_MM3)
                R = union_mask(Rc, R.shape) if Rc else R
            ref = R
    if vv is None:
        vv = float(np.prod(nib.load(segp).header.get_zooms()[:3]))

    rows = []
    for t in GRID:
        cls = components(prob >= t, vv, 0.0)
        hits = [cl_hits(c, ref) for c in cls] if ref is not None else [False] * len(cls)
        rows.append({"arm": arm, "dataset": dataset, "case_id": cid, "group": group,
                     "threshold": float(t), "n_clusters": len(cls),
                     "detected": bool(any(hits)),
                     "fp_clusters": int(len(cls) - sum(hits)),
                     "fp_vol_mm3": float(sum(c["vol_mm3"] for c, h in zip(cls, hits) if not h)),
                     "has_reference": ref is not None})
    gate = {"case_id": cid, "orient": how, "mismatch_vox": mism,
            "ref_vox": int(ref.sum()) if ref is not None else 0,
            "seconds": round(time.time() - t0, 1)}
    return rows, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bonn", "ideas"], required=True)
    ap.add_argument("--prob-dirs", nargs="+", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--arm", default="baseline5f")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()

    coh = pd.read_csv(a.cohort).set_index("case_id")
    tasks = []
    for d in a.prob_dirs:
        for npz in sorted(glob.glob(os.path.join(d, "*.npz"))):
            cid = os.path.basename(npz)[:-4]
            if cid in coh.index:
                tasks.append((npz, a.labels, a.dataset, str(coh.loc[cid].group), a.arm))
    print(f"{a.dataset}: {len(tasks)} cases over {len(a.prob_dirs)} probability directories", flush=True)
    assert tasks, "no cases matched the cohort file"

    rows, gates = [], []
    with Pool(a.jobs) as pool:
        for i, (r, g) in enumerate(pool.imap_unordered(one_case, tasks), 1):
            rows += r
            gates.append(g)
            print(f"  [{i}/{len(tasks)}] {g['case_id']} {g['orient']} mism={g['mismatch_vox']} {g['seconds']}s", flush=True)

    gdf = pd.DataFrame(gates).sort_values("case_id")
    gdf.to_csv(f"{a.out_prefix}_gate.csv", index=False)
    bad = gdf[gdf.mismatch_vox != 0]
    print(f"GATE {a.dataset}: {len(gdf)} cases, orientations {sorted(gdf.orient.unique())}, failing {len(bad)}", flush=True)
    if len(bad):
        print(bad.to_string(index=False), flush=True)
        sys.exit(2)

    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out_prefix}_raw.csv", index=False)
    pts = froc_points(df)
    pts.to_csv(f"{a.out_prefix}_points.csv", index=False)
    print(pts.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
