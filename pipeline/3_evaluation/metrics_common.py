"""Shared metric primitives. One definition of each metric, used by both evaluators.

Connected components are returned as voxel COORDINATE arrays, not boolean volumes. With
MIN_CLUSTER_MM3 = 0 an undertrained arm can emit thousands of single-voxel clusters, and a
boolean mask per component on a 173x214x168 grid is 6.2 MB each - a few hundred clusters
would exhaust memory. Coordinates cost 12 bytes per voxel, so a 2000-voxel cluster is 24 kB.
"""
from __future__ import annotations
import numpy as np, nibabel as nib
from scipy.ndimage import label as cclabel, binary_erosion
from scipy.spatial import cKDTree

CONNECTIVITY = np.ones((3, 3, 3), dtype=int)     # 26-connectivity, fixed for every arm
MIN_CLUSTER_MM3 = 0.0                            # locked on Bonn; see lock_postproc.json
MIN_CAVITY_MM3 = 100.0                           # R speckle filter (median smallest cc = 1 mm3)


def components(mask, voxvol, min_mm3=0.0):
    """Connected components as [{id, vol_mm3, n_vox, coords (N,3) int32}], largest first.

    One argsort over the label volume extracts every component's coordinates, instead of
    materialising `lab == i` once per component.
    """
    lab, n = cclabel(mask > 0, structure=CONNECTIVITY)
    if n == 0:
        return []
    flat = lab.ravel()
    counts = np.bincount(flat, minlength=n + 1)
    order = np.argsort(flat, kind="stable")
    starts = np.cumsum(np.concatenate(([0], counts)))      # starts[i] = first slot of label i
    out = []
    for i in range(1, n + 1):
        v = float(counts[i]) * voxvol
        if v < min_mm3:
            continue
        flat_idx = order[starts[i]:starts[i + 1]]
        coords = np.stack(np.unravel_index(flat_idx, lab.shape), axis=1).astype(np.int32)
        out.append({"id": int(i), "vol_mm3": v, "n_vox": int(counts[i]), "coords": coords})
    out.sort(key=lambda c: -c["vol_mm3"])
    return out


def cl_hits(cluster, ref_mask):
    """Does this cluster touch the reference mask?"""
    c = cluster["coords"]
    return bool(ref_mask[c[:, 0], c[:, 1], c[:, 2]].any())


def cl_values(cluster, volume):
    """Values of `volume` at this cluster's voxels."""
    c = cluster["coords"]
    return volume[c[:, 0], c[:, 1], c[:, 2]]


def union_mask(clusters, shape):
    m = np.zeros(shape, dtype=bool)
    for c in clusters:
        co = c["coords"]
        m[co[:, 0], co[:, 1], co[:, 2]] = True
    return m


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def surface_points(mask, affine):
    """World-space (mm) coordinates of surface voxels."""
    surf = mask & ~binary_erosion(mask)
    idx = np.argwhere(surf)
    if idx.size == 0:
        idx = np.argwhere(mask)
    return nib.affines.apply_affine(affine, idx)


def hd95(a, b, affine):
    if not a.any() or not b.any():
        return np.nan
    pa, pb = surface_points(a, affine), surface_points(b, affine)
    d1 = cKDTree(pb).query(pa)[0]
    d2 = cKDTree(pa).query(pb)[0]
    return float(max(np.percentile(d1, 95), np.percentile(d2, 95)))


def nsd(a, b, affine, tau=2.0):
    """Normalised surface Dice at tolerance tau mm."""
    if not a.any() or not b.any():
        return np.nan
    pa, pb = surface_points(a, affine), surface_points(b, affine)
    da = cKDTree(pb).query(pa)[0]
    db = cKDTree(pa).query(pb)[0]
    return float(((da <= tau).sum() + (db <= tau).sum()) / (len(da) + len(db)))


def cluster_surface_distance(cluster, ref_mask, affine, ref_tree=None):
    """Minimum distance (mm) from a cluster to the reference surface; 0 if it overlaps."""
    if cl_hits(cluster, ref_mask):
        return 0.0
    if not ref_mask.any():
        return np.inf
    tree = ref_tree if ref_tree is not None else cKDTree(surface_points(ref_mask, affine))
    pts = nib.affines.apply_affine(affine, cluster["coords"])
    return float(tree.query(pts)[0].min())


def load_bin(path):
    img = nib.load(path)
    return (np.asanyarray(img.dataobj) > 0), img.affine, float(np.prod(img.header.get_zooms()[:3]))
