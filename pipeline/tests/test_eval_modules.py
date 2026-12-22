"""Evaluation modules tested against synthetic masks with analytically known answers."""
import os

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

import eval_external
import eval_internal

AFF = np.diag([2.0, 2.0, 2.0, 1.0])          # 2 mm isotropic -> voxel volume 8 mm^3
TP, FP1, FP2 = 64 * 8, 27 * 8, 8 * 8          # volumes in mm^3 of the three internal clusters


def save(a, p):
    nib.save(nib.Nifti1Image(a.astype(np.uint8), AFF), p)


def blank():
    return np.zeros((40, 40, 40), np.uint8)


@pytest.fixture(scope="module")
def internal(tmp_path_factory):
    """One patient (lesion plus two false-positive clusters) and two controls."""
    W = str(tmp_path_factory.mktemp("internal"))
    for d in ("pred_i", "lab_i"):
        os.makedirs(f"{W}/{d}")
    # ground-truth lesion: 4x4x4 = 64 voxels = 512 mm^3 at [10:14]
    G = blank(); G[10:14, 10:14, 10:14] = 1
    # prediction: exactly overlaps the lesion, plus two separate clusters (3^3 = 27 and 2^3 = 8 voxels)
    P = blank(); P[10:14, 10:14, 10:14] = 1; P[25:28, 25:28, 25:28] = 1; P[32:34, 32:34, 32:34] = 1
    save(G, f"{W}/lab_i/BONN_X.nii.gz"); save(P, f"{W}/pred_i/BONN_X.nii.gz")
    H = blank(); H[5:7, 5:7, 5:7] = 1                       # control with one false-positive cluster
    save(H, f"{W}/pred_i/BONN_H.nii.gz")
    pd.DataFrame([
        {"case_id": "BONN_X", "group": "fcd", "fold": 0, "scanner": "TrioTim", "fl_is3D": True,
         "official_test": False, "histopathology": "IIb", "histo_confirmed": True, "latest_outcome": "IA"},
        {"case_id": "BONN_H", "group": "hc", "fold": 0, "scanner": "TrioTim", "fl_is3D": True,
         "official_test": False, "histopathology": "", "histo_confirmed": False, "latest_outcome": ""},
    ]).to_csv(f"{W}/coh_i.csv", index=False)
    di = eval_internal.evaluate(f"{W}/pred_i", f"{W}/lab_i", f"{W}/coh_i.csv", "T")

    save(blank(), f"{W}/pred_i/BONN_H2.nii.gz")             # a control with an empty prediction
    pd.DataFrame([{"case_id": "BONN_H2", "group": "hc", "fold": 0, "scanner": "TrioTim",
                   "fl_is3D": True, "official_test": False, "histopathology": "",
                   "histo_confirmed": False, "latest_outcome": ""}]).to_csv(f"{W}/coh_i2.csv", index=False)
    d2 = eval_internal.evaluate(f"{W}/pred_i", f"{W}/lab_i", f"{W}/coh_i2.csv", "T")
    return {"patient": di[di.case_id == "BONN_X"].iloc[0], "control": di[di.case_id == "BONN_H"].iloc[0],
            "empty_control": d2.iloc[0]}


@pytest.fixture(scope="module")
def external(tmp_path_factory):
    """Predictions scored against a resection cavity R, built in the order the checks need."""
    W = str(tmp_path_factory.mktemp("external"))
    for d in ("pred_e", "mask_e"):
        os.makedirs(f"{W}/{d}")
    # cavity R: 10x10x10 = 1000 voxels = 8000 mm^3, plus a 1-voxel speck that must be filtered out
    R = blank(); R[10:20, 10:20, 10:20] = 1; R[35, 35, 35] = 1
    # the cavity is read from the preprocessed labelsTr convention (<case_id>.nii.gz), not the
    # raw figshare layout; see the geometry note in eval_external.py
    save(R, f"{W}/mask_e/IDEAS_P1.nii.gz")
    # prediction: 5^3 = 125 voxels inside the cavity and 4^3 = 64 voxels far outside
    Pe = blank(); Pe[12:17, 12:17, 12:17] = 1; Pe[30:34, 30:34, 30:34] = 1
    save(Pe, f"{W}/pred_e/IDEAS_P1.nii.gz")
    Hc = blank(); Hc[5:7, 5:7, 5:7] = 1; Hc[20:22, 20:22, 20:22] = 1     # control with two clusters
    save(Hc, f"{W}/pred_e/IDEAS_C1.nii.gz")
    pd.DataFrame([
        {"case_id": "IDEAS_P1", "group": "fcd2", "subtype": "IIb", "scanner": "SIGNA HDx",
         "fl_is3D": False, "protocol_matched": False, "ILAE_Year1": "1", "mask_rel": "P1/P1_MaskInRawData.nii.gz"},
        {"case_id": "IDEAS_C1", "group": "hc", "subtype": "HC", "scanner": "DISCOVERY MR750",
         "fl_is3D": True, "protocol_matched": True, "ILAE_Year1": "", "mask_rel": ""},
    ]).to_csv(f"{W}/coh_e.csv", index=False)
    de = eval_external.evaluate(f"{W}/pred_e", f"{W}/mask_e", f"{W}/coh_e.csv", "T", tol_mm=5.0)

    # a cluster that starts 1 voxel (2 mm) outside the cavity face
    Pn = blank(); Pn[21:23, 12:14, 12:14] = 1
    save(Pn, f"{W}/pred_e/IDEAS_P2.nii.gz")
    save(R, f"{W}/mask_e/IDEAS_P2.nii.gz")
    pd.DataFrame([{"case_id": "IDEAS_P2", "group": "fcd2", "subtype": "IIa", "scanner": "SIGNA HDx",
                   "fl_is3D": False, "protocol_matched": False, "ILAE_Year1": "2",
                   "mask_rel": "P2/P2_MaskInRawData.nii.gz"}]).to_csv(f"{W}/coh_e2.csv", index=False)
    near_5mm = eval_external.evaluate(f"{W}/pred_e", f"{W}/mask_e", f"{W}/coh_e2.csv", "T", tol_mm=5.0).iloc[0]
    near_05mm = eval_external.evaluate(f"{W}/pred_e", f"{W}/mask_e", f"{W}/coh_e2.csv", "T", tol_mm=0.5).iloc[0]

    # a patient whose cavity label is missing
    save(Pe, f"{W}/pred_e/IDEAS_P3.nii.gz")
    pd.DataFrame([{"case_id": "IDEAS_P3", "group": "fcd2", "subtype": "IIb", "scanner": "SIGNA HDx",
                   "fl_is3D": False, "protocol_matched": False,
                   "ILAE_Year1": "1"}]).to_csv(f"{W}/coh_e3.csv", index=False)
    return {"frame": de, "patient": de[de.case_id == "IDEAS_P1"].iloc[0],
            "control": de[de.case_id == "IDEAS_C1"].iloc[0], "near_5mm": near_5mm, "near_05mm": near_05mm,
            "missing_cavity_args": (f"{W}/pred_e", f"{W}/mask_e", f"{W}/coh_e3.csv", "T")}


# ---------------- internal: metrics against a lesion mask ----------------
def test_internal_clusters(internal):
    x = internal["patient"]
    assert x.n_pred_clusters == 3
    assert (x.tp_clusters, x.fp_clusters) == (1, 2)
    assert np.isclose(x.fp_vol_mm3, FP1 + FP2)               # 27 + 8 voxels = 280 mm^3
    assert np.isclose(x.gt_vol_mm3, TP)                      # 512 mm^3


def test_internal_overlap_metrics(internal):
    x = internal["patient"]
    assert np.isclose(x.recall, 1.0)                         # lesion fully covered
    assert np.isclose(x.precision, TP / (TP + FP1 + FP2))
    assert np.isclose(x.dsc, 2 * TP / ((TP + FP1 + FP2) + TP))


def test_internal_detection(internal):
    x = internal["patient"]
    assert bool(x.detected)
    assert bool(x.top1_hit)                                  # the largest cluster hits the lesion


def test_internal_controls(internal):
    h, empty = internal["control"], internal["empty_control"]
    assert h.fp_clusters == 1 and not h.clean                # one cluster on a control is not clean
    assert bool(empty.clean) and empty.fp_clusters == 0      # an empty prediction is clean


# ---------------- external: containment, extra-resection clusters, speckle filter ----------------
def test_external_cavity_and_clusters(external):
    p1 = external["patient"]
    assert np.isclose(p1.cavity_vol_mm3, 1000 * 8)           # speck filtered: 8000 mm^3, not 8008
    assert p1.extra_resection_fp_clusters == 1
    assert p1.clusters_in_cavity == 1
    assert np.isclose(p1.containment_ratio, (125 * 8) / ((125 + 64) * 8))   # |P∩R| / |P|
    assert bool(p1.detected_strict)
    assert bool(p1.top1_largest_hit)


def test_external_control(external):
    c1 = external["control"]
    assert c1.extra_resection_fp_clusters == 2 and not c1.clean


def test_external_reports_no_dice_or_recall(external):
    assert not any(c in external["frame"].columns for c in ("dsc", "recall"))


def test_external_tolerance(external):
    """The brain-shift tolerance absorbs a near miss at 5 mm but not at 0.5 mm."""
    d3, d4 = external["near_5mm"], external["near_05mm"]
    assert not d3.detected_strict and d3.extra_resection_fp_clusters == 1
    assert bool(d3.detected_tol) and d3.extra_resection_fp_clusters_tol == 0
    assert not d4.detected_tol


def test_external_missing_cavity_raises(external):
    """A patient without a cavity label must raise, never be scored as a control: the control
    branch counts every predicted cluster as an extra-resection false positive."""
    with pytest.raises(FileNotFoundError):
        eval_external.evaluate(*external["missing_cavity_args"], tol_mm=5.0)

