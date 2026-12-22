#!/usr/bin/env python
"""
Symmetric preprocessing for Bonn (ds004199) and IDEAS (ds005602) -> nnU-Net v2 raw format.

The SAME operations, in the same order, with the same tool versions, are applied to both
cohorts. Asymmetry between cohorts is the main source of spurious extracranial false
positives, so every step here is cohort-agnostic by construction.

Order (per subject):
  1. reorient T1w, FLAIR and label to RAS+
  2. N4 bias-field correction (ANTs, shrink 4) on both image channels
  3. rigid co-registration FLAIR -> T1w (Mattes MI); everything lands in native T1w space
  4. the label is carried by the SAME transform as the image it was drawn on:
       Bonn  - label was drawn on FLAIR -> apply the FLAIR->T1w rigid transform, NN interp
       IDEAS - cavity was drawn on raw T1w -> identity resample onto the reoriented T1w grid
  5. write _0000 = T1w, _0001 = FLAIR, label as uint8
  6. skull-stripping happens later, once, over both cohorts (skullstrip_pass.py)

No template/MNI space is used, so no mask is ever interpolated into an atlas grid.

Implementation note: antspyx 0.6.3 has no from_nibabel/to_nibabel bridge, and building ANTs
images with ants.from_numpy discards origin and direction - the registration would then have
to re-derive the scanner alignment as a translation. Everything therefore round-trips through
NIfTI on disk via ants.image_read/image_write, which preserves spacing, origin and direction.

QC is reported in mm^3, never in voxel counts: the Bonn label lives on a thick-slice FLAIR
grid (e.g. 0.667x0.667x4.4 = 1.96 mm^3/voxel) and the T1w grid is ~1 mm^3/voxel, so voxel
counts roughly double across the regrid while the physical volume is unchanged.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, tempfile, traceback
import numpy as np, pandas as pd, nibabel as nib

BONN_ID, IDEAS_ID = 501, 502
ATOL_AFFINE = 1e-3     # Bonn ships 4 masks whose affine differs from its FLAIR by ~1e-3 mm


def vol_mm3(img):
    d = np.asanyarray(img.dataobj) > 0
    return float(d.sum()) * float(np.prod(img.header.get_zooms()[:3]))


def assert_geometry(a, b, what):
    if a.shape != b.shape:
        raise AssertionError(f"{what}: shape {a.shape} != {b.shape}")
    if not np.allclose(a.affine, b.affine, atol=ATOL_AFFINE):
        raise AssertionError(f"{what}: affine mismatch > {ATOL_AFFINE} mm")


def rigid_params(mat_files):
    """Translation magnitude (mm) and rotation angle (deg) of the rigid transform."""
    import ants
    try:
        tx = ants.read_transform(mat_files[0])
        p = np.asarray(tx.parameters, dtype=float)
        R, t = p[:9].reshape(3, 3), p[9:12]
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
        return float(np.linalg.norm(t)), float(ang)
    except Exception:
        return float("nan"), float("nan")


def process_subject(row, src_root, dataset, out_raw, tmp):
    import ants
    cid = row.case_id
    if dataset == "bonn":
        anat = f"{src_root}/BONN_DATASET/{row.sid}/anat"
        t1_p, fl_p = f"{anat}/{row.t1_files}", f"{anat}/{row.flair_files}"
        lb_p = f"{anat}/{row.roi_files}" if isinstance(row.roi_files, str) and row.roi_files else None
        lb_native_ref = fl_p                       # Bonn labels are drawn on the FLAIR
    else:
        sub = f"sub-{row.ID}"
        t1_p = f"{src_root}/IDEAS_DATASET/{sub}/anat/{sub}_T1w.nii.gz"
        fl_p = f"{src_root}/IDEAS_DATASET/{sub}/anat/{sub}_FLAIR.nii.gz"
        _mr = row.get("mask_rel")
        # read_csv(dtype=str) leaves missing values as float NaN, which is TRUTHY -
        # an isinstance check is required or every control would look like it had a mask
        lb_p = f"{src_root}/IDEAS_DATASET/{_mr}" if isinstance(_mr, str) and _mr else None
        lb_native_ref = t1_p                       # IDEAS cavities are drawn on the raw T1w

    rec = {"case_id": cid, "dataset": dataset}

    # ---- 1. reorient everything to RAS+ and stage on disk so ANTs keeps the geometry ----
    t1_n = nib.as_closest_canonical(nib.load(t1_p))
    fl_n = nib.as_closest_canonical(nib.load(fl_p))
    rec["t1_shape_in"], rec["t1_zooms"] = str(t1_n.shape), str(tuple(round(float(z), 3) for z in t1_n.header.get_zooms()[:3]))
    rec["fl_slice_mm"] = float(max(nib.load(fl_p).header.get_zooms()[:3]))

    p_t1, p_fl = f"{tmp}/t1.nii.gz", f"{tmp}/fl.nii.gz"
    nib.save(t1_n, p_t1); nib.save(fl_n, p_fl)

    lb_n = None
    if lb_p:
        lb_raw = nib.load(lb_p)
        assert_geometry(lb_raw, nib.load(lb_native_ref), f"{cid}: label vs its native reference")
        rec["label_mm3_in"] = vol_mm3(lb_raw)
        lb_n = nib.as_closest_canonical(lb_raw)
        nib.save(nib.Nifti1Image((np.asanyarray(lb_n.dataobj) > 0).astype(np.uint8),
                                 lb_n.affine, lb_n.header), f"{tmp}/lb.nii.gz")

    # ---- 2. N4 on both channels ----------------------------------------------------------
    a_t1, a_fl = ants.image_read(p_t1), ants.image_read(p_fl)
    a_t1 = ants.n4_bias_field_correction(a_t1, mask=ants.get_mask(a_t1), shrink_factor=4)
    a_fl = ants.n4_bias_field_correction(a_fl, mask=ants.get_mask(a_fl), shrink_factor=4)

    # ---- 3. rigid FLAIR -> T1w -----------------------------------------------------------
    reg = ants.registration(fixed=a_t1, moving=a_fl, type_of_transform="Rigid",
                            aff_metric="mattes", random_seed=42)
    a_fl_reg = reg["warpedmovout"]
    rec["rigid_translation_mm"], rec["rigid_rotation_deg"] = rigid_params(reg["fwdtransforms"])

    # ---- 4. carry the label with the transform of the image it was drawn on --------------
    a_lb_reg = None
    if lb_n is not None:
        a_lb = ants.image_read(f"{tmp}/lb.nii.gz")
        tlist = reg["fwdtransforms"] if dataset == "bonn" else []
        a_lb_reg = ants.apply_transforms(fixed=a_t1, moving=a_lb, transformlist=tlist,
                                         interpolator="nearestNeighbor")

    # ---- 5. write nnU-Net raw ------------------------------------------------------------
    ds_dir = f"{out_raw}/Dataset{BONN_ID if dataset == 'bonn' else IDEAS_ID}_" \
             f"{'BonnFCD' if dataset == 'bonn' else 'IDEAS'}"
    os.makedirs(f"{ds_dir}/imagesTr", exist_ok=True)
    os.makedirs(f"{ds_dir}/labelsTr", exist_ok=True)
    ants.image_write(a_t1,     f"{ds_dir}/imagesTr/{cid}_0000.nii.gz")
    ants.image_write(a_fl_reg, f"{ds_dir}/imagesTr/{cid}_0001.nii.gz")

    im0 = nib.load(f"{ds_dir}/imagesTr/{cid}_0000.nii.gz")
    im1 = nib.load(f"{ds_dir}/imagesTr/{cid}_0001.nii.gz")
    assert_geometry(im1, im0, f"{cid}: FLAIR vs T1w after registration")

    if a_lb_reg is None and dataset == "bonn":
        # Controls are lesion-free, not label-free: nnU-Net needs a label volume for every
        # training case. An all-background label is the correct statement of "no lesion here".
        z = nib.Nifti1Image(np.zeros(im0.shape, dtype=np.uint8), im0.affine, im0.header)
        z.set_data_dtype(np.uint8)
        nib.save(z, f"{ds_dir}/labelsTr/{cid}.nii.gz")
        rec["label_mm3_in"] = 0.0
        rec["label_mm3_out"] = 0.0
        rec["label_is_control"] = True

    if a_lb_reg is not None:
        ants.image_write(a_lb_reg, f"{tmp}/lb_out.nii.gz")
        lo = nib.load(f"{tmp}/lb_out.nii.gz")
        d = (np.asanyarray(lo.dataobj) > 0).astype(np.uint8)
        out_lb = nib.Nifti1Image(d, im0.affine, im0.header)
        out_lb.set_data_dtype(np.uint8)
        assert_geometry(out_lb, im0, f"{cid}: final label vs T1w")
        nib.save(out_lb, f"{ds_dir}/labelsTr/{cid}.nii.gz")
        rec["label_mm3_out"] = vol_mm3(out_lb)
        rec["label_vol_ratio"] = rec["label_mm3_out"] / max(rec["label_mm3_in"], 1e-9)
        if rec["label_mm3_out"] == 0:
            raise AssertionError(f"{cid}: label annihilated by resampling")
    return rec


def _worker(args):
    """Runs in a pool process. ITK threads are capped per worker so N workers x T threads
    does not oversubscribe the machine."""
    row_d, src_root, dataset, out_raw, itk_threads = args
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(itk_threads)
    import pandas as _pd
    row = _pd.Series(row_d)
    tmp = tempfile.mkdtemp(prefix="prep_")
    try:
        return process_subject(row, src_root, dataset, out_raw, tmp), None
    except Exception as e:
        return {"case_id": row_d.get("case_id")}, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["bonn", "ideas"], required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--src", default=os.environ.get("FCD_SRC", "data/source"))
    ap.add_argument("--out", default=os.environ.get("nnUNet_raw", "nnUNet_raw"))
    ap.add_argument("--dry-run", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--itk-threads", type=int, default=4)
    a = ap.parse_args()

    df = pd.read_csv(a.cohort, dtype=str)
    if a.dry_run:
        df = df.head(a.dry_run)
    jobs = [(r.to_dict(), a.src, a.dataset, a.out, a.itk_threads) for _, r in df.iterrows()]

    qc, failed = [], []
    if a.workers > 1:
        import concurrent.futures as cf, multiprocessing as mp
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex:
            for n, (rec, err) in enumerate(ex.map(_worker, jobs), 1):
                if err:
                    failed.append({"case_id": rec.get("case_id"), "error": err})
                    print(f"[{n}/{len(jobs)}] FAILED {rec.get('case_id')}: {err.splitlines()[0]}", flush=True)
                else:
                    qc.append(rec)
                    print(f"[{n}/{len(jobs)}] {rec['case_id']}  rigid {rec['rigid_translation_mm']:.2f} mm /"
                          f" {rec['rigid_rotation_deg']:.2f} deg"
                          + (f"  label {rec['label_mm3_in']:.0f} -> {rec['label_mm3_out']:.0f} mm3"
                             f" (x{rec['label_vol_ratio']:.3f})" if "label_mm3_out" in rec else "  [no label]"),
                          flush=True)
    else:
        for n, j in enumerate(jobs, 1):
            rec, err = _worker(j)
            if err:
                failed.append({"case_id": rec.get("case_id"), "error": err}); print(f"[{n}] FAILED", err, flush=True)
            else:
                qc.append(rec); print(f"[{n}/{len(jobs)}] {rec['case_id']}", flush=True)

    d = pd.DataFrame(qc)
    d.to_csv(f"qc_preprocess_{a.dataset}.csv", index=False)
    print(f"\n{len(qc)} ok, {len(failed)} failed")
    if len(d) and "label_vol_ratio" in d:
        r = d["label_vol_ratio"].dropna()
        if len(r):
            print(f"label VOLUME ratio (mm3 out / mm3 in): min {r.min():.4f} "
                  f"median {r.median():.4f} max {r.max():.4f}")
    if len(d):
        print(f"rigid FLAIR->T1w: translation max {d.rigid_translation_mm.max():.2f} mm, "
              f"rotation max {d.rigid_rotation_deg.max():.2f} deg")
    if failed:
        json.dump(failed, open(f"failed_{a.dataset}.json", "w"), indent=2)
        sys.exit(1)


if __name__ == "__main__":
    main()
