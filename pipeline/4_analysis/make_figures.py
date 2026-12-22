#!/usr/bin/env python3
"""Draw Figures 1-4 of the manuscript from the per-case result files.

Run from anywhere:  python make_figures.py [--root PROJECT_ROOT] [--out OUTPUT_DIR]

By default the project root is two folders above this file (the folder that holds
results/ and pipeline/), and the figures are written to paper/figures/.

Inputs (all relative to the project root):
  results/tables/default_out_of_fold.csv
  results/tables/ideas_external.csv
  results/tables/gradient_curves.csv
  results/source_data/training_curves_all_runs.csv
  results/source_data/froc_points_bonn_out_of_fold.csv
  results/source_data/froc_points_ideas_external.csv
and, for the MRI slices in Figure 1 and the example cases in Figures 2 and 3 (chosen by the rules in
pick_examples), the T1w and FLAIR images, reference mask and model prediction of five subjects, the fixed split
(config/frozen/splits_final.json), the cohort tables (config/cohort/) and one FLAIR as released
(data/source/BONN_DATASET/):
  nnunet/raw/Dataset501_BonnFCD/{imagesTr,labelsTr}/, nnunet/raw/Dataset502_IDEAS/{imagesTr,labelsTr}/
  nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_*/validation/
  nnunet/pred_ideas_baseline5f/
Needs nibabel for those panels.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# One look for all four figures -------------------------------------------------
C = dict(bonn="#0072B2", ideas="#D55E00", default="#222222", grey="#6B6B6B", light="#BDBDBD")
QC = {1.5: "#009E73", 1.0: "#8C8C8C", 0.7: "#E69F00", 0.5: "#CC79A7", 0.3: "#7B3294"}   # line colours
QT = {1.5: "#00785A", 1.0: "#5A5A5A", 0.7: "#8A5F00", 0.5: "#A0457B", 0.3: "#7B3294"}   # darker shades for text
QLS = {1.5: (0, (5, 1.5)), 1.0: "-", 0.7: (0, (1, 1)), 0.5: (0, (3, 1, 1, 1)), 0.3: "-"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# Figure 1 ----------------------------------------------------------------------
def _canonical(path):
    import nibabel as nib
    im = nib.as_closest_canonical(nib.load(path))
    return np.asarray(im.dataobj, dtype=np.float32), [float(z) for z in im.header.get_zooms()[:3]]


def _thumb(ax, vol, zooms, mask, k, thr=0.0):
    """Axial slice k of a stored volume with the reference mask outlined; left of the image is the patient's right."""
    sl = vol[:, :, k].T; m = mask[:, :, k].T; dx, dy = zooms[0], zooms[1]
    ys, xs = np.where(sl > thr); pad = 4
    x0, x1, y0, y1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, sl.shape[1]), max(ys.min() - pad, 0), min(ys.max() + pad + 1, sl.shape[0])
    lo, hi = np.percentile(vol[vol > thr], [1, 99.7])
    ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=[0, sl.shape[1] * dx, 0, sl.shape[0] * dy], interpolation="bilinear")
    if m.any():
        X = (np.arange(sl.shape[1]) + 0.5) * dx; Y = (np.arange(sl.shape[0]) + 0.5) * dy
        ax.contour(X, Y, m.astype(float), [0.5], colors=["#F0E442"], linewidths=0.8, linestyles=[(0, (3, 1.5))])
    ax.set_xlim(x1 * dx, x0 * dx); ax.set_ylim(y0 * dy, y1 * dy); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
    for s in ax.spines.values():
        s.set_visible(False)


def fig1(root, out, close=True):
    """Study design. Every picture is read from the project files: the MRI slices are the two example patients
    chosen by pick_examples (their preprocessed T1w and FLAIR, and the Bonn patient's FLAIR as released), each on
    the axial slice with the largest area of the reference mask; the fold bars are counted from the fixed split;
    the loss curves are the Tsallis loss formula for the five q values of the study."""
    import json
    from matplotlib.patches import Rectangle
    plt.rcParams["savefig.bbox"] = "standard"
    ex = pick_examples(root); bid, iid = ex["bonn_detected"].case_id, ex["ideas_detected"].case_id
    cb = pd.read_csv(root / "config/cohort/cohort_bonn.csv"); row = cb[cb.case_id == bid].iloc[0]
    braw = root / "nnunet/raw/Dataset501_BonnFCD"; iraw = root / "nnunet/raw/Dataset502_IDEAS"; src_dir = root / "data/source/BONN_DATASET" / row.sid / "anat"
    bt1, bz = _canonical(braw / f"imagesTr/{bid}_0000.nii.gz"); bfl, _ = _canonical(braw / f"imagesTr/{bid}_0001.nii.gz")
    bm = _canonical(braw / f"labelsTr/{bid}.nii.gz")[0] > 0; kb = int(bm.sum(axis=(0, 1)).argmax())
    it1, iz = _canonical(iraw / f"imagesTr/{iid}_0000.nii.gz"); ifl, _ = _canonical(iraw / f"imagesTr/{iid}_0001.nii.gz")
    im_ = _canonical(iraw / f"labelsTr/{iid}.nii.gz")[0] > 0; ki = int(im_.sum(axis=(0, 1)).argmax())
    rfl, rz = _canonical(src_dir / row.flair_files); rm = _canonical(src_dir / row.roi_files)[0] > 0
    kr = int(rm.sum(axis=(0, 1)).argmax()); rthr = 0.12 * float(np.percentile(rfl, 99.5))
    grp = dict(zip(cb.case_id, cb.group))
    folds = [pd.Series([grp[c] for c in f["val"]]).value_counts().to_dict() for f in json.load(open(root / "config/frozen/splits_final.json"))]
    n_b = cb.groupby("group").size(); ci = pd.read_csv(root / "config/cohort/cohort_ideas.csv"); n_i = ci.groupby(ci.group.eq("hc")).size()

    H = 93.0; fig = plt.figure(figsize=(7.2, 6.7)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off")

    def ax_at(x, y, w, h):
        return fig.add_axes([x / 100, y / H, w / 100, h / H])

    def box(x, y, w, h, ec=C["grey"], ls="-", lw=1.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=ec, lw=lw, ls=ls))

    def head(x, y, t, ha="left"):
        ax.text(x, y, t, fontsize=8, fontweight="bold", color=C["default"], va="top", ha=ha)

    def body(x, y, t, ha="left", va="top"):
        ax.text(x, y, t, fontsize=7.2, color=C["default"], va=va, ha=ha, linespacing=1.35)

    def cap(x, y, t):
        ax.text(x, y, t, fontsize=7, color=C["grey"], va="bottom", ha="center")

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=C["grey"], ls=ls, shrinkA=0, shrinkB=0))

    for y, t in [(76, "Data"), (44, "Phase 1"), (13, "Phase 2")]:
        ax.text(0.6, y, t, fontsize=9, fontweight="bold", va="center", ha="left", color=C["default"])
    for y in (58.5, 28.5):
        ax.plot([0.6, 99.4], [y, y], color=C["light"], lw=0.6)
    X1, W1, X2, W2, X3, W3 = 9.5, 35.5, 49.5, 25.5, 79.5, 20; TW, TH = 10.4, 11.0
    # Data
    for (y, col, nm, txt, t1, fl, z, m, k) in [
            (77, C["bonn"], "Bonn", f"{n_b['fcd']} patients\n{n_b['hc']} controls\nSiemens 3 T\nReference:\nlesion mask", bt1, bfl, bz, bm, kb),
            (61, C["ideas"], "IDEAS", f"{n_i[False]} patients\n{n_i[True]} controls\nGE 3 T\nReference:\nresection cavity", it1, ifl, iz, im_, ki)]:
        box(X1, y, W1, 14.5, ec=col, lw=1.5); head(X1 + 1.2, y + 13.3, nm); body(X1 + 1.2, y + 10.4, txt)
        for j, (v, lab) in enumerate([(t1, "T1w"), (fl, "FLAIR")]):
            xx = X1 + 12.9 + j * (TW + 0.9); _thumb(ax_at(xx, y + 0.9, TW, TH), v, z, m, k); cap(xx + TW / 2, y + 12.1, lab)
    box(X2, 61, W2, 30.5); head(X2 + W2 / 2, 90.3, "Same preprocessing", ha="center")
    body(X2 + 1.4, 87.2, "1. Reorientation to RAS+\n2. N4 bias correction\n3. Rigid FLAIR-to-T1w registration\n4. Brain extraction (HD-BET)")
    _thumb(ax_at(X2 + 1.3, 62.0, TW, TH), rfl, rz, rm, kr, thr=rthr); cap(X2 + 1.3 + TW / 2, 73.2, "FLAIR as released")
    _thumb(ax_at(X2 + 13.8, 62.0, TW, TH), bfl, bz, bm, kb); cap(X2 + 13.8 + TW / 2, 73.2, "Preprocessed")
    arrow(X2 + 11.9, 67.5, X2 + 13.6, 67.5)
    box(X3, 77, W3, 14.5, ec=C["bonn"], lw=1.5); head(X3 + W3 / 2, 90.3, "Five fixed folds", ha="center"); u = 0.42
    for i, f in enumerate(folds):
        yb = 87.1 - i * 1.25
        ax.add_patch(Rectangle((X3 + 3.6, yb), f["fcd"] * u, 0.8, fc=C["bonn"], ec=C["bonn"], lw=0.6))
        ax.add_patch(Rectangle((X3 + 3.6 + f["fcd"] * u + 0.5, yb), f["hc"] * u, 0.8, fc="white", ec=C["bonn"], lw=0.8))
        ax.text(X3 + 2.8, yb + 0.4, str(i), fontsize=7, ha="right", va="center", color=C["default"])
    assert len({(f["fcd"], f["hc"]) for f in folds}) == 1
    body(X3 + W3 / 2, 77.6, f"{folds[0]['fcd']} patients (filled) and\n{folds[0]['hc']} controls (open) per fold", ha="center", va="bottom")
    box(X3, 61, W3, 14.5, ec=C["ideas"], lw=1.5); head(X3 + W3 / 2, 74.3, "Held out", ha="center")
    body(X3 + W3 / 2, 71.0, "Not used for training,\nmodel selection or\nthreshold choice", ha="center")
    arrow(X1 + W1 + 0.4, 84.2, X2 - 0.5, 80); arrow(X1 + W1 + 0.4, 68.2, X2 - 0.5, 72.5); arrow(X2 + W2 + 0.4, 80, X3 - 0.5, 84.2); arrow(X2 + W2 + 0.4, 72.5, X3 - 0.5, 68.2)
    # Phase 1
    box(X1, 31, W1, 25.5); head(X1 + 1.2, 55.3, "Six loss arms on fold 0")
    body(X1 + 1.2, 52.2, "nnU-Net default (Dice + cross-entropy)\nand five Tsallis losses, bounded for q < 1")
    la = ax_at(X1 + 5.6, 36.2, W1 - 7.4, 10.6); p = np.logspace(-4, 0, 600)
    for q in [1.5, 1.0, 0.7, 0.5, 0.3]:
        la.plot(p, -np.log(p) if q == 1.0 else (1 - p ** (1 - q)) / (1 - q), color=QC[q], ls=QLS[q], lw=1.3)
    la.set_xscale("log"); la.set_xlim(1e-4, 1); la.set_ylim(0, 8); la.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); la.set_yticks([0, 4, 8])
    la.tick_params(labelsize=7, length=2.5, pad=1.5); la.minorticks_off()
    for s_ in ("top", "right"):
        la.spines[s_].set_visible(False)
    la.set_xlabel("Predicted probability of the true class", fontsize=7.2, labelpad=1.5); la.set_ylabel("Loss", fontsize=7.2, labelpad=1.5)
    for q, (xx, yy) in {1.5: (0.06, 6.9), 1.0: (1.1e-3, 7.3), 0.7: (1.6e-4, 4.1), 0.3: (1.6e-4, 0.62)}.items():
        la.text(xx, yy, f"q = {q}", color=QT[q], fontsize=7, va="center", ha="left")
    la.text(2.2e-4, 1.98, "q = 0.5", color=QT[0.5], fontsize=7, va="center", ha="left", zorder=5, bbox=dict(fc="white", ec="none", pad=0.4))
    box(X2, 40.5, W2, 16); head(X2 + W2 / 2, 55.3, "Screening rule", ha="center")
    body(X2 + W2 / 2, 52.1, "Sensitivity at 1 false positive\nper scan, with guards on\ndetection and stable training;\nonly q < 1 arms could advance", ha="center")
    box(X3, 40.5, W3, 16); head(X3 + W3 / 2, 55.3, "Outcome", ha="center"); body(X3 + W3 / 2, 52.1, "No q < 1 arm trained\nstably; the default\nmodel advances alone", ha="center")
    box(X2, 31, W2 + W3 + 4.5, 6.6, ls=(0, (3, 2)))
    body(X2 + (W2 + W3 + 4.5) / 2, 34.3, "Post hoc: seed repeats, fold 1 repeats and\na balanced batch sampler for q < 1", ha="center", va="center")
    arrow(X1 + W1 + 0.4, 48.5, X2 - 0.5, 48.5); arrow(X2 + W2 + 0.4, 48.5, X3 - 0.5, 48.5); arrow(X2 + W2 / 2, 40.2, X2 + W2 / 2, 37.9, ls=(0, (2, 1.5)))
    # Phase 2
    box(X1, 2, W1, 23); head(X1 + W1 / 2, 23.8, "Default nnU-Net", ha="center")
    body(X1 + W1 / 2, 20.4, "3D full resolution, T1w + FLAIR input\n\nOne model per fold, 1,000 epochs each\n\nPlan, split and threshold (0.5)\nfixed in advance", ha="center")
    box(X2, 2, W2, 23, ec=C["bonn"], lw=1.5); head(X2 + W2 / 2, 23.8, "Bonn: out-of-fold test", ha="center")
    body(X2 + W2 / 2, 20.4, f"{len(cb)} subjects, each scored by\nthe model that had not seen it\n\nLesion detection, Dice,\nfalse-positive clusters,\ncontrol specificity", ha="center")
    box(X3, 2, W3, 23, ec=C["ideas"], lw=1.5); head(X3 + W3 / 2, 23.8, "IDEAS: external test", ha="center")
    body(X3 + W3 / 2, 20.4, "Five-model ensemble,\nno adaptation\n\nExtra-resection clusters,\ncontainment, detection,\nFROC curves", ha="center")
    arrow(X1 + W1 + 0.4, 13.5, X2 - 0.5, 13.5); arrow(X2 + W2 + 0.4, 13.5, X3 - 0.5, 13.5)
    fig.savefig(out / "fig1_study_design.pdf")
    if close:
        plt.close(fig)
    plt.rcParams["savefig.bbox"] = "tight"
    return fig


# Example cases (panels c-e of Figure 2, c-d of Figure 3) -------------------------
REF_C, PRED_C = "#F0E442", "#56B4E9"          # reference outline (dashed), model prediction outline (solid)
REF_LS = (0, (3, 1.5))


def pick_examples(root):
    """Choose the example cases by fixed rules, so that none is picked by eye.

    Bonn: the detected lesion whose Dice is nearest the median Dice of detected lesions; the missed lesion whose
    volume is nearest the median volume of missed lesions; of the controls with a false-positive cluster, the one
    with the median false-positive volume.
    IDEAS: the detected patient whose containment is nearest the median containment of patients with a prediction;
    of the patients with no prediction, the one whose cavity volume is nearest their median."""
    oof = pd.read_csv(root / "results/tables/default_out_of_fold.csv"); ide = pd.read_csv(root / "results/tables/ideas_external.csv")
    f = oof[oof.group == "fcd"].copy(); f["det"] = f.detected.astype(str).eq("True")
    d, m = f[f.det], f[~f.det]

    def near(g, col, v):
        return g.iloc[int((g[col] - v).abs().values.argmin())]

    h = oof[(oof.group == "hc") & (oof.fp_clusters > 0)].sort_values("fp_vol_mm3")
    p = ide[ide.group != "hc"].copy(); p["det"] = p.detected_strict.astype(str).eq("True")
    wp, m0 = p[p.n_pred_clusters > 0], p[p.n_pred_clusters == 0]
    return dict(bonn_detected=near(d, "dsc", d.dsc.median()), bonn_missed=near(m, "gt_vol_mm3", m.gt_vol_mm3.median()),
                bonn_control=h.iloc[len(h) // 2],
                ideas_detected=near(p[p.det], "containment_ratio", wp.containment_ratio.median()),
                ideas_missed=near(m0, "cavity_vol_mm3", m0.cavity_vol_mm3.median()))


def case_files(root, cid, fold=None):
    """FLAIR image (channel 0001), reference mask and model prediction of one subject."""
    if cid.startswith("BONN"):
        raw = root / "nnunet/raw/Dataset501_BonnFCD"
        pred = root / f"nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{int(fold)}/validation/{cid}.nii.gz"
    else:
        raw = root / "nnunet/raw/Dataset502_IDEAS"
        pred = root / f"nnunet/pred_ideas_baseline5f/{cid}.nii.gz"
    return raw / f"imagesTr/{cid}_0001.nii.gz", raw / f"labelsTr/{cid}.nii.gz", pred


def example_panel(ax, root, cid, fold, focus, title, zoom=True):
    """Axial FLAIR slice of one subject with the reference and the prediction outlined.

    The slice is the one with the largest area of the focus mask ("reference" or "prediction"). Nothing is
    drawn that is not in the files: the image is windowed and cropped to the brain, and the two masks are
    outlined at their voxel boundaries. Left of the image is the patient's right."""
    import nibabel as nib
    fl, rf, pr = case_files(root, cid, fold)
    img = nib.as_closest_canonical(nib.load(fl)); vol = np.asarray(img.dataobj, dtype=np.float32)
    ref = np.asarray(nib.as_closest_canonical(nib.load(rf)).dataobj) > 0
    pred = np.asarray(nib.as_closest_canonical(nib.load(pr)).dataobj) > 0
    assert vol.shape == ref.shape == pred.shape, (cid, vol.shape, ref.shape, pred.shape)
    dx, dy, dz = (float(v) for v in img.header.get_zooms()[:3])
    fm = pred if focus == "prediction" else ref
    k = int(fm.sum(axis=(0, 1)).argmax())
    sl, r2, p2, f2 = vol[:, :, k].T, ref[:, :, k].T, pred[:, :, k].T, fm[:, :, k].T
    ys, xs = np.where(sl > 0); pad = 5
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, sl.shape[1]); y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, sl.shape[0])
    lo, hi = np.percentile(vol[vol > 0], [1, 99.7])
    X = (np.arange(sl.shape[1]) + 0.5) * dx; Y = (np.arange(sl.shape[0]) + 0.5) * dy

    def draw(a_, lw):
        a_.imshow(sl, cmap="gray", vmin=lo, vmax=hi, origin="lower", extent=[0, sl.shape[1] * dx, 0, sl.shape[0] * dy], interpolation="bilinear")
        if r2.any():
            a_.contour(X, Y, r2.astype(float), [0.5], colors=[REF_C], linewidths=lw, linestyles=[REF_LS])
        if p2.any():
            a_.contour(X, Y, p2.astype(float), [0.5], colors=[PRED_C], linewidths=lw)
        a_.set_xticks([]); a_.set_yticks([])

    draw(ax, 1.0)
    ax.set_xlim(x1 * dx, x0 * dx); ax.set_ylim(y0 * dy, y1 * dy)     # x reversed: radiological convention
    for s in ax.spines.values():
        s.set_visible(False)
    fy, fx = np.where(f2); cx, cy = (fx.mean() + 0.5) * dx, (fy.mean() + 0.5) * dy
    left = cx > (x0 + x1) / 2 * dx                                   # focus is on the left half of the picture
    low = cy < (y0 + y1) / 2 * dy
    if zoom:
        half = 16.0                                                   # 32 mm field of view
        ins = ax.inset_axes([0.62 if left else 0.0, 0.62 if low else 0.0, 0.38, 0.38])
        draw(ins, 1.2); ins.set_xlim(cx + half, cx - half); ins.set_ylim(cy - half, cy + half)
        for s in ins.spines.values():
            s.set_visible(True); s.set_color("white"); s.set_linewidth(0.8)
        ax.indicate_inset_zoom(ins, edgecolor="white", alpha=1.0, lw=0.8)
    # 2 cm scale bar in the bottom corner on the side of the focus, where no inset can be
    bx = 0.06 if left else 0.94; w = 20.0 / ((x1 - x0) * dx)
    by = 0.05 if (not zoom or not low) else 0.93
    ax.plot([bx, bx + w] if left else [bx - w, bx], [by, by], transform=ax.transAxes, color="white", lw=1.5, solid_capstyle="butt")
    ax.text(bx + w / 2 if left else bx - w / 2, by + 0.025, "2 cm", transform=ax.transAxes, color="white", fontsize=7, ha="center", va="bottom")
    ax.text(0.02, 0.5, "R", transform=ax.transAxes, color="white", fontsize=7, ha="left", va="center")
    ax.set_title(title, loc="left", x=0.10)
    vv = dx * dy * dz; inter = float((ref & pred).sum())
    return dict(case=cid, slice=k, voxel_mm3=vv, ref_mm3=float(ref.sum()) * vv, pred_mm3=float(pred.sum()) * vv,
                dice=2 * inter / float(ref.sum() + pred.sum()) if (ref.sum() + pred.sum()) else float("nan"),
                contained=inter / float(pred.sum()) if pred.sum() else float("nan"))


def outline_legend(ax, ref_label, y):
    ax.legend(handles=[Line2D([], [], color=REF_C, lw=1.6, ls=REF_LS, label=ref_label), Line2D([], [], color=PRED_C, lw=1.6, label="Model prediction")],
              loc="upper center", bbox_to_anchor=(0.5, y), ncol=2, columnspacing=1.5, handlelength=2.4, facecolor="#3A3A3A", frameon=True, edgecolor="none", labelcolor="white")


# Figure 2 ----------------------------------------------------------------------
def fig2(root, out, close=True):
    oof = pd.read_csv(root / "results/tables/default_out_of_fold.csv")
    f = oof[oof.group == "fcd"].copy()
    f["dsc"] = f.dsc.fillna(0); f["detected"] = f.detected.astype(bool)
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(8.1, 6.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 2.7], hspace=0.72)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=0.30)
    a = fig.add_subplot(top[0]); b = fig.add_subplot(top[1])
    xs = list(range(5)) + [5.6]; labs = []; rows = []
    for x, k in zip(xs, list(range(5)) + ["All"]):
        g = f if k == "All" else f[f.fold == k]
        d = g[g.detected]; m = g[~g.detected]; w = 0.22 if k != "All" else 0.30
        a.scatter(x + rng.uniform(-w, w, len(d)), d.dsc, s=14, color=C["bonn"], alpha=0.75, lw=0, zorder=3)
        a.scatter(x + rng.uniform(-w, w, len(m)), m.dsc, s=14, facecolors="white", edgecolors=C["bonn"], lw=0.8, zorder=3)
        a.plot([x - 0.33, x + 0.33], [g.dsc.median()] * 2, color=C["default"], lw=2, zorder=4)
        a.plot([x - 0.33, x + 0.33], [d.dsc.median()] * 2, color=C["default"], lw=1.2, ls=(0, (2, 1.5)), zorder=4)
        labs.append(f"{k}\n{len(d)}/{len(g)}")
        if k != "All":
            rows.append((k, g.dsc.mean(), d.dsc.mean()))
    a.set_xticks(xs); a.set_xticklabels(labs); a.set_xlabel("Validation fold (lesions detected / patients)")
    a.set_ylabel("Dice per patient"); a.set_ylim(-0.06, 1.0); a.set_xlim(-0.6, 6.15); a.set_title("Dice of each patient, by fold")
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=C["bonn"], ms=4, label="Detected lesion"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=C["bonn"], ms=4, label="Missed lesion (Dice 0)"),
                      Line2D([], [], color=C["default"], lw=2, label="Median, all patients"),
                      Line2D([], [], color=C["default"], lw=1.2, ls=(0, (2, 1.5)), label="Median, detected only")],
             loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, columnspacing=1.2, handlelength=1.6)
    for k, m_all, m_det in rows:
        b.plot([k, k], [m_all, m_det], color=C["light"], lw=1.5, zorder=1)
    b.scatter([r[0] for r in rows], [r[1] for r in rows], s=34, color=C["default"], zorder=3, label="All patients (missed = 0)")
    b.scatter([r[0] for r in rows], [r[2] for r in rows], s=34, marker="s", facecolors="white", edgecolors=C["default"], lw=1.2, zorder=3, label="Detected lesions only")
    b.set_xticks(range(5)); b.set_xlabel("Validation fold"); b.set_ylabel("Mean Dice"); b.set_ylim(0, 0.8); b.set_xlim(-0.5, 4.5)
    b.set_title("Fold means, both conventions"); b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1)
    letter(a, "a", -0.13); letter(b, "b", -0.2)
    # c-e: one example of each outcome, chosen by rule (see pick_examples)
    ex = pick_examples(root); bot = gs[1].subgridspec(1, 3, wspace=0.05); info = []
    for i, (key, focus, lab) in enumerate([("bonn_detected", "reference", "Detected lesion, Dice {dsc:.2f}"),
                                           ("bonn_missed", "reference", "Missed lesion"),
                                           ("bonn_control", "prediction", "False positive in a control")]):
        r = ex[key]; ax = fig.add_subplot(bot[i])
        info.append(example_panel(ax, root, r.case_id, r.fold, focus, lab.format(dsc=r.dsc if pd.notna(r.dsc) else 0)))
        letter(ax, "cde"[i], 0.0)
        if i == 1:
            outline_legend(ax, "Reference lesion mask", -0.03)
    fig.savefig(out / "fig2_internal_benchmark.pdf")
    if close:
        plt.close(fig)
    return fig, info


# Figure 4 (loss ablation) ------------------------------------------------------
def fig_ablation(root, out):          # Figure 4 of the manuscript
    grad = pd.read_csv(root / "results/tables/gradient_curves.csv")
    cv = pd.read_csv(root / "results/source_data/training_curves_all_runs.csv")

    def meta(r):
        m = re.search(r"_q(\d\d)", r)
        return pd.Series(dict(q=int(m.group(1)) / 10 if m else None, bal="Bal" in r, fold=1 if r.endswith("_f1") else 0))

    runs = cv.groupby("run").agg(n=("epoch", "size"), nz=("validation_pseudo_dice", lambda s: int((s > 0).sum()))).reset_index()
    runs = pd.concat([runs, runs.run.apply(meta)], axis=1); runs["pct"] = 100 * runs.nz / runs.n
    sub = runs[(runs.q < 1) & runs.q.notna()].copy()
    sub = sub[~((sub.bal) & (sub.n == 1000))]          # the 1,000-epoch balanced run is reported in Table 4
    ph = {"nnUNetTrainer": ("Default loss", C["default"], "-", 1.6), "nnUNetTrainerTsallis_q10": ("q = 1.0", QC[1.0], QLS[1.0], 1.2),
          "nnUNetTrainerTsallis_q15": ("q = 1.5", QC[1.5], QLS[1.5], 1.2), "nnUNetTrainerTsallis_q07": ("q = 0.7", QC[0.7], QLS[0.7], 1.8),
          "nnUNetTrainerTsallis_q05": ("q = 0.5", QC[0.5], QLS[0.5], 1.8), "nnUNetTrainerTsallis_q03": ("q = 0.3", QC[0.3], QLS[0.3], 1.2)}
    fig = plt.figure(figsize=(7.45, 6.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.82], hspace=0.78, wspace=0.36)
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1]); c = fig.add_subplot(gs[1, :])
    # a: Phase 1 training curves
    for r, (lab, col, ls, lw) in ph.items():
        s = cv[cv.run == r].sort_values("epoch")
        y = s.validation_pseudo_dice.rolling(15, center=True, min_periods=1).median()
        a.plot(s.epoch, y, color=col, ls=ls, lw=lw, label=lab, zorder=3 if "Tsallis_q0" in r else 2)
    a.set_xlabel("Training epoch"); a.set_ylabel("Validation Dice per epoch"); a.set_xlim(-15, 1000); a.set_ylim(-0.03, 0.8)
    a.set_xticks([0, 250, 500, 750, 1000]); a.set_title("Phase 1 arms on fold 0")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.5, handlelength=2.2)
    # b: every run with q < 1
    xpos = {0.7: 0, 0.5: 1, 0.3: 2}
    for (q, bal), grp in sub.groupby(["q", "bal"]):
        grp = grp.sort_values(["pct", "n", "fold"]); k = len(grp)
        offs = np.linspace(-0.2, 0.2, k) if k > 1 else [0]
        for off, (_, r) in zip(offs, grp.iterrows()):
            mk = "s" if r.bal else ("^" if r.fold == 1 else ("D" if r.n == 1000 else "o"))
            b.scatter(xpos[q] + (0.33 if bal else -0.12) + off, r.pct, s=26, marker=mk, facecolors=QC[q] if bal else "white", edgecolors=QC[q], lw=1.1, zorder=3, clip_on=False)
    b.set_xticks([0, 1, 2]); b.set_xticklabels(["0.7", "0.5", "0.3"]); b.set_xlabel("Tsallis index q")
    b.set_ylabel("Epochs with non-zero\nvalidation Dice (%)"); b.set_ylim(-6, 106); b.set_xlim(-0.55, 2.6); b.set_title("All runs with q < 1")
    b.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=C["grey"], ms=5, label="Standard, 200 epochs"),
                      Line2D([], [], marker="D", ls="", mfc="white", mec=C["grey"], ms=5, label="Standard, 1,000 epochs"),
                      Line2D([], [], marker="^", ls="", mfc="white", mec=C["grey"], ms=5, label="Standard, fold 1"),
                      Line2D([], [], marker="s", ls="", color=C["grey"], ms=5, label="Balanced, 200 epochs")],
             loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.2, handletextpad=0.3, title="Batch sampling and run", title_fontsize=8)
    # c: gradient magnitude
    g = grad[(grad.p >= 1e-6) & (grad.p <= 0.999)]
    for q in [1.5, 1.0, 0.7, 0.5, 0.3]:
        c.plot(g.p, np.abs(g[f"analytic_q{q}"]), color=QC[q], ls=QLS[q], lw=1.5)
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlabel("Predicted probability of the true class"); c.set_ylabel("Gradient magnitude")
    c.set_xlim(1e-6, 1.5); c.set_ylim(2e-6, 5e3); c.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); c.set_yticks([1e-4, 1e-2, 1, 1e2])
    c.set_title("Loss gradient as a function of q")
    for q, (x, y, t, va) in {1.5: (1.5e-6, 1100, "q = 1.5", "bottom"), 1.0: (1.5e-6, 1.9, "q = 1.0 (cross-entropy)", "bottom"),
                             0.7: (1.5e-6, 0.04, "q = 0.7", "bottom"), 0.5: (1.5e-6, 0.0025, "q = 0.5", "bottom"), 0.3: (4e-6, 5.5e-5, "q = 0.3", "top")}.items():
        c.text(x, y, t, color=QT[q], fontsize=8, va=va)
    letter(a, "a", -0.19); letter(b, "b", -0.24); letter(c, "c", -0.08)
    fig.savefig(out / "fig4_loss_ablation.pdf"); plt.close(fig)


# Figure 3 (external validation) ------------------------------------------------
def fig_external(root, out, close=True):   # Figure 3 of the manuscript
    sd = root / "results/source_data"
    fb = pd.read_csv(sd / "froc_points_bonn_out_of_fold.csv"); fi = pd.read_csv(sd / "froc_points_ideas_external.csv")
    ide = pd.read_csv(root / "results/tables/ideas_external.csv")
    cr = ide[ide.group != "hc"].dropna(subset=["containment_ratio"]).copy(); cr["det"] = cr.detected_strict.astype(bool)
    fig = plt.figure(figsize=(8.1, 6.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 2.7], hspace=0.52)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.75, 1], wspace=0.30)
    a = fig.add_subplot(top[0]); b = fig.add_subplot(top[1])
    for d, col, nm in [(fb, C["bonn"], "Bonn, out-of-fold"), (fi, C["ideas"], "IDEAS, external")]:
        d = d.sort_values("threshold", ascending=False)
        a.plot(d.mean_fp_per_scan, d.sensitivity, color=col, lw=1.4, marker="o", ms=3.5, mfc="white", mec=col, mew=1, zorder=2)
        r = d[d.threshold == 0.5].iloc[0]; a.plot(r.mean_fp_per_scan, r.sensitivity, marker="o", ms=8, color=col, mec="white", mew=0.8, zorder=4)
        e = d[d.threshold == 0.001].iloc[0]
        a.annotate(nm, (e.mean_fp_per_scan, e.sensitivity), xytext=(6, 0), textcoords="offset points", va="center", color=col, fontsize=8)
    a.set_xlim(-0.02, 0.86); a.set_ylim(0.45, 0.82); a.set_xlabel("Mean false-positive clusters per scan"); a.set_ylabel("Detection sensitivity")
    a.set_title("Sensitivity gained by lowering the threshold")
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=C["grey"], ms=8, mec="white", label="Threshold 0.5"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=C["grey"], ms=3.5, mew=1, label="Other thresholds (0.99 to 0.001)")],
             loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.5)
    rng = np.random.default_rng(3); x = rng.uniform(-0.16, 0.16, len(cr))
    b.scatter(x[cr.det.values], cr.containment_ratio[cr.det], s=22, color=C["ideas"], alpha=0.8, lw=0, zorder=3)
    b.scatter(x[~cr.det.values], cr.containment_ratio[~cr.det], s=22, facecolors="white", edgecolors=C["ideas"], lw=1, zorder=3)
    med = cr.containment_ratio.median()
    b.plot([-0.3, 0.3], [med] * 2, color=C["default"], lw=2, zorder=4); b.text(0.34, med, f"median {med:.2f}", va="center", fontsize=8)
    b.set_xlim(-0.6, 1.0); b.set_ylim(-0.05, 1.05); b.set_xticks([]); b.set_xlabel(f"IDEAS patients with a prediction (n = {len(cr)})")
    b.set_ylabel("Fraction of predicted volume\ninside the resection cavity"); b.set_title("Containment in the cavity")
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=C["grey"], ms=5, label="Detected"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=C["grey"], ms=5, mew=1, label="Not detected")],
             loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.5)
    letter(a, "a", -0.12); letter(b, "b", -0.30)
    # c-d: one detected and one undetected IDEAS patient, chosen by rule (see pick_examples)
    ex = pick_examples(root); bot = gs[1].subgridspec(1, 4, width_ratios=[0.5, 1, 1, 0.5], wspace=0.05); info = []
    for i, (key, focus, lab) in enumerate([("ideas_detected", "prediction", "Detected, containment {c:.2f}"),
                                           ("ideas_missed", "reference", "Not detected, no prediction")]):
        r = ex[key]; ax = fig.add_subplot(bot[i + 1])
        info.append(example_panel(ax, root, r.case_id, None, focus, lab.format(c=r.containment_ratio if pd.notna(r.containment_ratio) else 0), zoom=False))
        letter(ax, "cd"[i], 0.0)
    outline_legend(fig.add_subplot(bot[1:3], frameon=False, xticks=[], yticks=[]), "Resection cavity", -0.03)
    fig.savefig(out / "fig3_external_froc.pdf")
    if close:
        plt.close(fig)
    return fig, info


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=here.parents[1], help="project root (holds results/ and pipeline/)")
    ap.add_argument("--out", type=Path, default=None, help="folder for the PDF files (default: paper/figures)")
    a = ap.parse_args()
    a.out = a.out or a.root / "paper" / "figures"
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    fig1(a.root, a.out); fig2(a.root, a.out); fig_external(a.root, a.out); fig_ablation(a.root, a.out)
    print("wrote", sorted(p.name for p in a.out.glob("fig*.pdf")))


if __name__ == "__main__":
    main()
