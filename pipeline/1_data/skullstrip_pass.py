#!/usr/bin/env python
"""
Single symmetric skull-stripping pass over BOTH cohorts (HD-BET 2.0.1).

One predictor instance, one weights release, identical TTA settings, applied to every
scan in Bonn and IDEAS. The brain mask is derived from the T1w channel only and then
applied to BOTH channels, so the two modalities can never disagree about the brain
boundary and the two cohorts can never differ in extracranial coverage - the main
source of spurious extracranial false positives.

Labels are NOT masked. Lesion voxels falling outside the brain mask are reported as a
QC statistic (label_retention_in_brain); a value below 1.0 means HD-BET clipped cortex
that the manual annotation calls lesion, which would be a preprocessing defect rather
than something to silently delete.
"""
from __future__ import annotations
import argparse, os, shutil, tempfile
import numpy as np, nibabel as nib, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.environ.get("nnUNet_raw", "nnUNet_raw"))
    ap.add_argument("--datasets", nargs="+", default=["Dataset501_BonnFCD", "Dataset502_IDEAS"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", default="qc_skullstrip.csv")
    a = ap.parse_args()

    from HD_BET.hd_bet_prediction import get_hdbet_predictor, hdbet_predict
    from HD_BET.entry_point import maybe_download_parameters
    import torch

    maybe_download_parameters()
    predictor = get_hdbet_predictor(use_tta=not a.no_tta,
                                    device=torch.device(a.device), verbose=False)

    tmp_in = tempfile.mkdtemp(prefix="hdbet_in_")
    tmp_out = tempfile.mkdtemp(prefix="hdbet_out_")
    index = {}
    for ds in a.datasets:
        img_dir = f"{a.raw}/{ds}/imagesTr"
        if not os.path.isdir(img_dir):
            continue
        for f in sorted(os.listdir(img_dir)):
            if f.endswith("_0000.nii.gz"):
                cid = f[:-len("_0000.nii.gz")]
                os.symlink(os.path.abspath(f"{img_dir}/{f}"), f"{tmp_in}/{cid}.nii.gz")
                index[cid] = ds
    print(f"HD-BET over {len(index)} T1w volumes from {sorted(set(index.values()))}", flush=True)

    hdbet_predict(tmp_in, tmp_out, predictor,
                  keep_brain_mask=True, compute_brain_extracted_image=False)

    produced = sorted(os.listdir(tmp_out))
    print("HD-BET produced (first 6):", produced[:6], flush=True)

    def mask_path(cid):
        for cand in (f"{cid}_bet.nii.gz", f"{cid}_mask.nii.gz", f"{cid}.nii.gz"):
            p = f"{tmp_out}/{cand}"
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"no HD-BET mask for {cid}; folder holds {produced[:10]}")

    rows = []
    for cid, ds in index.items():
        img_dir, lbl_dir = f"{a.raw}/{ds}/imagesTr", f"{a.raw}/{ds}/labelsTr"
        bm = nib.load(mask_path(cid))
        bmd = (np.asanyarray(bm.dataobj) > 0)
        rec = {"case_id": cid, "dataset": ds,
               "brain_vox": int(bmd.sum()), "brain_frac": float(bmd.mean())}
        for ch in ("0000", "0001"):
            p = f"{img_dir}/{cid}_{ch}.nii.gz"
            im = nib.load(p)
            if im.shape != bmd.shape:
                raise AssertionError(f"{cid}: channel {ch} shape {im.shape} != brain mask {bmd.shape}")
            d = np.asanyarray(im.dataobj).astype("float32")
            rec[f"nonzero_frac_before_{ch}"] = float((d != 0).mean())
            d = d * bmd
            nib.save(nib.Nifti1Image(d, im.affine, im.header), p)
            rec[f"nonzero_frac_after_{ch}"] = float((d != 0).mean())
        lp = f"{lbl_dir}/{cid}.nii.gz"
        if os.path.exists(lp):
            ld = np.asanyarray(nib.load(lp).dataobj) > 0
            n = int(ld.sum())
            rec["label_vox"] = n
            rec["label_retention_in_brain"] = float((ld & bmd).sum() / n) if n else np.nan
        rows.append(rec)
        msg = f"  {cid}: brain_frac {rec['brain_frac']:.3f}"
        if "label_retention_in_brain" in rec:
            msg += f", label retention {rec['label_retention_in_brain']:.4f}"
        print(msg, flush=True)

    # also persist the brain masks - needed later to restrict FP counting to intracranial space
    keep = f"{a.raw}/brainmasks"
    os.makedirs(keep, exist_ok=True)
    for cid in index:
        shutil.copy(mask_path(cid), f"{keep}/{cid}_brainmask.nii.gz")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    shutil.rmtree(tmp_in, ignore_errors=True)
    shutil.rmtree(tmp_out, ignore_errors=True)

    print("\n=== skull-strip QC ===")
    print(df.groupby("dataset")["brain_frac"].describe().to_string())
    if "label_retention_in_brain" in df:
        r = df["label_retention_in_brain"].dropna()
        print(f"label retention inside brain mask: n={len(r)} min={r.min():.4f} "
              f"mean={r.mean():.4f} n_below_0.99={(r < 0.99).sum()}")
        if (r < 0.95).any():
            print("WARNING: >5% of lesion outside brain mask in:")
            print(df.loc[df.label_retention_in_brain < 0.95,
                         ["case_id", "label_retention_in_brain"]].to_string(index=False))


if __name__ == "__main__":
    main()
