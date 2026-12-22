#!/usr/bin/env python
"""Byte-identity gate on the re-downloaded sources.

Recomputes SHA-256 of every file named in transfer_manifest.csv (1272 rows) and
compares it to the manifest produced from the originally audited tree. Exits
non-zero on any mismatch or missing file, so a silently different OpenNeuro
release cannot propagate into the frozen-plan pipeline.

Missing resection masks are reported separately: they are not on OpenNeuro and
must be supplied by hand, so their absence is a distinct, actionable failure.
"""
import argparse, hashlib, sys
import pandas as pd

ROOT = {"bonn": "BONN_DATASET", "ideas": "IDEAS_DATASET"}

# Documented as absent from the published OpenNeuro release (ds005602 v1.0.0) while being
# present in the originally audited tree. Their content is already carried in
# cohort_ideas.csv, so nothing downstream reads them: expected-absent, not a failure.
KNOWN_ABSENT = {("ideas", "Metadata_Release_Anon.csv"),
                ("ideas", "Metadata_Controls_Release.csv")}


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--allow-missing-masks", action="store_true",
                    help="treat absent IDEAS resection masks as a warning, not a failure. "
                         "They are not published on OpenNeuro and must be supplied by hand; "
                         "Bonn preprocessing and Phase 1 training do not depend on them.")
    a = ap.parse_args()

    m = pd.read_csv(a.manifest, dtype={"dataset": str, "rel": str, "role": str,
                                       "bytes": "int64", "sha256": str})
    missing, mismatch, ok = [], [], 0
    for r in m.itertuples(index=False):
        p = f"{a.src}/{ROOT[r.dataset]}/{r.rel}"
        try:
            if sha256(p) == r.sha256:
                ok += 1
            else:
                mismatch.append((r.dataset, r.role, r.rel))
        except FileNotFoundError:
            missing.append((r.dataset, r.role, r.rel))

    print(f"manifest rows {len(m)}   verified {ok}   mismatch {len(mismatch)}   missing {len(missing)}")
    by_role = m.groupby(["dataset", "role"]).size().to_dict()
    print("expected by dataset/role:", by_role)

    known = [x for x in missing if (x[0], x[2]) in KNOWN_ABSENT]
    miss_masks = [x for x in missing if x[1] == "mask" and x[0] == "ideas"]
    miss_other = [x for x in missing if x not in miss_masks and x not in known]
    if known:
        print(f"\nnote: {len(known)} file(s) absent from the published release by record, "
              f"content already in cohort_ideas.csv:")
        for d, role, rel in known:
            print("   -", rel)
    if miss_masks:
        print(f"\n!! {len(miss_masks)} IDEAS resection masks absent. These are NOT on OpenNeuro;")
        print("   place them at <src>/IDEAS_DATASET/masks/<ID>/<ID>_MaskInRawData.nii.gz")
        for d, role, rel in miss_masks[:5]:
            print("   -", rel)
    for label, rows in (("MISSING", miss_other), ("MISMATCHED", mismatch)):
        if rows:
            print(f"\n!! {len(rows)} {label} (first 20):")
            for d, role, rel in rows[:20]:
                print(f"   {d:6s} {role:8s} {rel}")

    fatal = bool(mismatch) or bool(miss_other) or (bool(miss_masks) and not a.allow_missing_masks)
    if fatal:
        sys.exit(1)
    if miss_masks:
        print(f"\nGATE PASSED WITH WARNING: every OpenNeuro file is byte-identical to the audited "
              f"tree; {len(miss_masks)} resection masks are still absent and must be supplied "
              f"before IDEAS preprocessing or external validation.")
    else:
        print("\nGATE PASSED: every source file is byte-identical to the audited tree.")


if __name__ == "__main__":
    main()
