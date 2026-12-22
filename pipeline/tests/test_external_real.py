"""eval_external.py on real IDEAS geometry with synthetic predictions.

The model never sees Dataset 502 here: predictions are constructed on the real cavity grids
(same shape, same affine). This tests what synthetic fixtures cannot: real affines and
orientations, real cavity speckle, the MIN_CAVITY_MM3 filter on the released masks, the
control branch on real control cases and the surface-distance tolerance at real voxel spacing.

Each prediction is built so that the expected answer is known:
  inside  : a cube strictly within the cavity   -> 1 cluster in the cavity
  outside : a cube far from the cavity          -> 1 extra-resection cluster
  both                                          -> containment = Vin / (Vin + Vout)
  control : two cubes on a control case         -> 2 extra-resection clusters, not clean
"""
import os

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import eval_external
from metrics_common import MIN_CAVITY_MM3, components


def cube_at(shape, centre, half):
    m = np.zeros(shape, np.uint8)
    sl = tuple(slice(max(0, c - half), min(s, c + half)) for c, s in zip(centre, shape))
    m[sl] = 1
    return m


@pytest.fixture(scope="module")
def scored(ideas_labels, cohort_dir, tmp_path_factory):
    LAB, COH = ideas_labels, str(cohort_dir / "cohort_ideas.csv")
    coh = pd.read_csv(COH).set_index("case_id")
    pats = sorted(os.path.basename(p).replace(".nii.gz", "") for p in os.listdir(LAB))
    ctrls = [c for c in coh.index if coh.loc[c, "group"] == "hc"][:2]
    pick = pats[:3]
    PD = str(tmp_path_factory.mktemp("pred"))
    expect = {}

    for cid in pick:
        im = nib.load(f"{LAB}/{cid}.nii.gz"); R = np.asanyarray(im.dataobj).astype(np.uint8)
        vv = float(np.abs(np.linalg.det(im.affine)))
        Rc = components(R, vv, MIN_CAVITY_MM3)
        big = max(Rc, key=lambda c: c["vol_mm3"])
        ctr = big["coords"].mean(0).round().astype(int)
        inside = cube_at(R.shape, ctr, 3) & (R > 0)        # strictly inside the cavity
        # a far-away cube: mirror the centroid across the volume, clipped
        far = np.array([R.shape[0] - ctr[0], ctr[1], ctr[2]])
        far[0] = int(np.clip(far[0], 6, R.shape[0] - 7))
        outside = cube_at(R.shape, far, 3)
        outside[R > 0] = 0                                  # guarantee no overlap
        P = ((inside + outside) > 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(P, im.affine), f"{PD}/{cid}.nii.gz")
        vin, vout = inside.sum() * vv, outside.sum() * vv
        expect[cid] = dict(cont=vin / (vin + vout) if (vin + vout) else np.nan, raw_cav=R.sum() * vv)

    for cid in ctrls:
        ref = nib.load(f"{LAB}/{pick[0]}.nii.gz")           # controls have no label; borrow a grid
        sh = ref.shape
        P = ((cube_at(sh, (sh[0]//3, sh[1]//3, sh[2]//3), 3)
              + cube_at(sh, (2*sh[0]//3, 2*sh[1]//3, sh[2]//2), 3)) > 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(P, ref.affine), f"{PD}/{cid}.nii.gz")

    df = eval_external.evaluate(PD, LAB, COH, "TEST", tol_mm=5.0)
    return {"frame": df, "patients": pick, "controls": ctrls, "expect": expect}


def test_patients(scored):
    df = scored["frame"]
    for cid in scored["patients"]:
        r = df[df.case_id == cid].iloc[0]; e = scored["expect"][cid]
        assert r.clusters_in_cavity == 1, cid
        assert r.extra_resection_fp_clusters == 1, cid
        assert np.isclose(r.containment_ratio, e["cont"], atol=1e-6), cid
        assert bool(r.detected_strict), cid
        assert r.cavity_vol_mm3 <= e["raw_cav"] + 1e-6, f"{cid}: the speckle filter only removes volume"


def test_controls(scored):
    df = scored["frame"]
    for cid in scored["controls"]:
        r = df[df.case_id == cid].iloc[0]
        assert r.extra_resection_fp_clusters == 2, cid
        assert not bool(r.clean), cid
        assert pd.isna(r.get("containment_ratio", np.nan)), f"{cid}: a control has no cavity columns"


def test_no_dice_or_recall_reported_against_the_cavity(scored):
    assert not any(c in scored["frame"].columns for c in ("dsc", "recall"))

