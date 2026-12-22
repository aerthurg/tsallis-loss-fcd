#!/usr/bin/env python
"""Overlay PNGs for visual sign-off of the symmetric preprocessing.

For each case: T1w (_0000) and FLAIR (_0001) in the SAME native T1w grid, shown at the
same three voxel coordinates, with the lesion/cavity label contoured in red. If FLAIR
co-registration failed, anatomy between the two rows will not line up at identical
coordinates. Background outside the brain must be exactly zero in both rows.
"""
from __future__ import annotations
import argparse, os
import numpy as np, nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage


def _win(d):
    v = d[d > 0]
    return (0, 1) if v.size == 0 else (float(np.percentile(v, 1)), float(np.percentile(v, 99)))


def panel(ax, sl, lab_sl, title, vmin, vmax):
    ax.imshow(np.rot90(sl), cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    if lab_sl is not None and lab_sl.any():
        ax.contour(np.rot90(lab_sl), levels=[0.5], colors="red", linewidths=1.0)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def make_fig(cid, t1p, flp, lbp, out_png):
    t1 = nib.load(t1p); fl = nib.load(flp)
    a, b = np.asanyarray(t1.dataobj).astype("float32"), np.asanyarray(fl.dataobj).astype("float32")
    lab = None
    if lbp and os.path.exists(lbp):
        lab = (np.asanyarray(nib.load(lbp).dataobj) > 0)

    if lab is not None and lab.any():
        ctr = np.round(ndimage.center_of_mass(lab)).astype(int)
        where = "lesion centroid"
    else:
        ctr = np.round(ndimage.center_of_mass(a > 0)).astype(int)
        where = "brain centroid"
    i, j, k = [int(np.clip(ctr[n], 0, a.shape[n] - 1)) for n in range(3)]

    v1, v2 = _win(a); w1, w2 = _win(b)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    cuts = [("sag i=%d" % i, np.s_[i, :, :]), ("cor j=%d" % j, np.s_[:, j, :]),
            ("ax  k=%d" % k, np.s_[:, :, k])]
    for col, (nm, sl) in enumerate(cuts):
        panel(axes[0, col], a[sl], None if lab is None else lab[sl], f"T1w  {nm}", v1, v2)
        panel(axes[1, col], b[sl], None if lab is None else lab[sl], f"FLAIR {nm}", w1, w2)
    bg = f"bg zero: T1 {100*(a==0).mean():.1f}%  FLAIR {100*(b==0).mean():.1f}%"
    lb = "" if lab is None else f"   label {int(lab.sum())} vox"
    fig.suptitle(f"{cid}   shape {a.shape}   cuts at {where}   {bg}{lb}", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return dict(case_id=cid, shape=str(a.shape), cut=where,
                t1_zero_frac=float((a == 0).mean()), fl_zero_frac=float((b == 0).mean()),
                label_vox=0 if lab is None else int(lab.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.environ.get("nnUNet_raw", "nnUNet_raw"))
    ap.add_argument("--datasets", nargs="+", default=["Dataset501_BonnFCD", "Dataset502_IDEAS"])
    ap.add_argument("--outdir", default="qc_overlays")
    ap.add_argument("--max-per-dataset", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    import pandas as pd
    rows = []
    for ds in a.datasets:
        img = f"{a.raw}/{ds}/imagesTr"
        if not os.path.isdir(img):
            continue
        cids = sorted(f[:-len("_0000.nii.gz")] for f in os.listdir(img) if f.endswith("_0000.nii.gz"))
        if a.max_per_dataset:
            cids = cids[:a.max_per_dataset]
        for cid in cids:
            rows.append(make_fig(cid, f"{img}/{cid}_0000.nii.gz", f"{img}/{cid}_0001.nii.gz",
                                 f"{a.raw}/{ds}/labelsTr/{cid}.nii.gz",
                                 f"{a.outdir}/{cid}.png"))
            print("overlay", cid, flush=True)
    pd.DataFrame(rows).to_csv(f"{a.outdir}/overlay_index.csv", index=False)
    print(f"{len(rows)} overlays -> {a.outdir}")


if __name__ == "__main__":
    main()
