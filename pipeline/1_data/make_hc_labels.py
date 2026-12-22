#!/usr/bin/env python
"""Repair pass: write an all-background label for every Dataset501 case that has none.

Bonn controls are lesion-free, not label-free - nnU-Net refuses a training case without a
label volume. Idempotent; prints what it created.
"""
import argparse, os
import numpy as np, nibabel as nib

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.environ.get("nnUNet_raw", "nnUNet_raw"))
ap.add_argument("--dataset", default="Dataset501_BonnFCD")
a = ap.parse_args()

img, lbl = f"{a.raw}/{a.dataset}/imagesTr", f"{a.raw}/{a.dataset}/labelsTr"
os.makedirs(lbl, exist_ok=True)
cids = sorted(f[:-len("_0000.nii.gz")] for f in os.listdir(img) if f.endswith("_0000.nii.gz"))
made = []
for cid in cids:
    p = f"{lbl}/{cid}.nii.gz"
    if os.path.exists(p):
        continue
    ref = nib.load(f"{img}/{cid}_0000.nii.gz")
    z = nib.Nifti1Image(np.zeros(ref.shape, dtype=np.uint8), ref.affine, ref.header)
    z.set_data_dtype(np.uint8)
    nib.save(z, p)
    made.append(cid)
print(f"{len(cids)} images, {len(os.listdir(lbl))} labels; created {len(made)} all-background labels")
if made:
    print("first 5:", made[:5])
