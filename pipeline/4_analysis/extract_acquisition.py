"""Collect MRI acquisition parameters for every scan used in the study.

Reads the BIDS sidecar (.json) and the NIfTI header of each T1w and FLAIR volume listed in the
cohort tables and writes one row per scan to results/source_data/acquisition_per_scan.csv.
Nothing is typed by hand. Run from anywhere:  python extract_acquisition.py
"""
import csv, gzip, json, struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "data" / "source"
COH = ROOT / "config" / "cohort"
KEYS = ["ManufacturersModelName", "MagneticFieldStrength", "MRAcquisitionType", "RepetitionTime",
        "EchoTime", "InversionTime", "FlipAngle", "SliceThickness", "ReceiveCoilName", "ProtocolName"]


def header(path):
    """Matrix size and voxel size (mm) from a NIfTI-1 header."""
    with gzip.open(path, "rb") as fh:
        h = fh.read(348)
    dim = struct.unpack("<8h", h[40:56])
    pix = struct.unpack("<8f", h[76:108])
    return dim[1:4], tuple(round(float(v), 4) for v in pix[1:4])


def row(cohort, case, group, modality, nii):
    side = Path(str(nii).replace(".nii.gz", ".json"))
    meta = json.loads(side.read_text()) if side.exists() else {}
    dim, pix = header(nii)
    out = {"cohort": cohort, "case_id": case, "group": group, "modality": modality, "file": nii.name,
           "dim_x": dim[0], "dim_y": dim[1], "dim_z": dim[2],
           "vox_x_mm": pix[0], "vox_y_mm": pix[1], "vox_z_mm": pix[2]}
    out.update({k: meta.get(k, "") for k in KEYS})
    return out


rows = []
for r in csv.DictReader(open(COH / "cohort_bonn.csv")):
    d = SRC / "BONN_DATASET" / r["sid"] / "anat"
    rows.append(row("Bonn", r["case_id"], r["group"], "T1w", d / r["t1_files"]))
    rows.append(row("Bonn", r["case_id"], r["group"], "FLAIR", d / r["flair_files"]))
for r in csv.DictReader(open(COH / "cohort_ideas.csv")):
    d = SRC / "IDEAS_DATASET" / f"sub-{r['ID']}" / "anat"
    for m in ("T1w", "FLAIR"):
        rows.append(row("IDEAS", r["case_id"], r["group"], m, d / f"sub-{r['ID']}_{m}.nii.gz"))

out = ROOT / "results" / "source_data" / "acquisition_per_scan.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} scans -> {out}")
