"""froc_sweep.py on real Bonn geometry with synthetic probability maps.

No model output is used: probability volumes are built on the real label grids, so the FROC
answer is known in advance. This covers what synthetic cubes cannot: the npz layout nnU-Net
writes, the shape agreement check, the control branch and the monotonicity of the curve.
"""
import os

import numpy as np
import pandas as pd
import pytest

import froc_sweep
from metrics_common import load_bin


@pytest.fixture(scope="module")
def sweep(bonn_labels, cohort_dir, tmp_path_factory):
    LAB, COH = bonn_labels, str(cohort_dir / "cohort_bonn.csv")
    coh = pd.read_csv(COH).set_index("case_id")
    fcd = [c for c in coh.index if coh.loc[c, "group"] == "fcd"][:2]
    hc = [c for c in coh.index if coh.loc[c, "group"] != "fcd"][:2]
    PD = str(tmp_path_factory.mktemp("prob"))

    for cid in fcd:
        G, aff, vv = load_bin(f"{LAB}/{cid}.nii.gz")
        prob = np.zeros(G.shape, np.float32)
        prob[G > 0] = 0.95                               # confident on the true lesion
        # one weak false-positive blob away from the lesion, visible only below threshold 0.5
        z = np.zeros(G.shape, bool); c = [s // 4 for s in G.shape]
        z[c[0]:c[0]+5, c[1]:c[1]+5, c[2]:c[2]+5] = True
        z &= ~(G > 0)
        prob[z] = 0.30
        np.savez_compressed(f"{PD}/{cid}.npz", probabilities=np.stack([1 - prob, prob], 0))

    for cid in hc:
        G, aff, vv = load_bin(f"{LAB}/{fcd[0]}.nii.gz")
        prob = np.zeros(G.shape, np.float32)
        c = [s // 3 for s in G.shape]
        prob[c[0]:c[0]+4, c[1]:c[1]+4, c[2]:c[2]+4] = 0.80
        np.savez_compressed(f"{PD}/{cid}.npz", probabilities=np.stack([1 - prob, prob], 0))

    df = froc_sweep.sweep(PD, LAB, COH, "TEST", "bonn", [0.20, 0.50, 0.90])
    return {"per_case": df, "points": froc_sweep.froc_points(df), "fcd": fcd, "hc": hc}


def test_patients_across_thresholds(sweep):
    for cid in sweep["fcd"]:
        g = sweep["per_case"][sweep["per_case"].case_id == cid].set_index("threshold")
        assert g.loc[0.20].fp_clusters >= 1, f"{cid}: weak false positive present at t=0.20"
        assert g.loc[0.50].fp_clusters == 0, f"{cid}: weak false positive gone at t=0.50"
        assert bool(g.loc[0.90].detected), f"{cid}: lesion still hit at t=0.90"


def test_controls_across_thresholds(sweep):
    for cid in sweep["hc"]:
        g = sweep["per_case"][sweep["per_case"].case_id == cid].set_index("threshold")
        assert g.loc[0.50].fp_clusters == 1, f"{cid}: control false positive at t=0.50"
        assert g.loc[0.90].fp_clusters == 0, f"{cid}: control false positive gone at t=0.90"


def test_mean_fp_per_scan_is_non_increasing_in_threshold(sweep):
    fp = sweep["points"].sort_values("threshold").mean_fp_per_scan.values
    assert all(np.diff(fp) <= 1e-9), list(np.round(fp, 3))


def test_three_dimensional_probability_array_is_refused(tmp_path):
    """The loader must refuse a 3-D array instead of silently slicing it."""
    bad = os.path.join(tmp_path, "bad.npz")
    np.savez_compressed(bad, probabilities=np.zeros((8, 8, 8), np.float32))
    with pytest.raises(AssertionError):
        froc_sweep.load_prob(bad)

