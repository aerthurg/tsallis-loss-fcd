#!/usr/bin/env python
"""Two ordered stages around nnUNetv2_plan_and_preprocess.

  --stage json    BEFORE planning: write dataset.json for Dataset501 and Dataset502.
                  nnUNetv2_plan_and_preprocess reads dataset.json, so it must already exist.
  --stage splits  AFTER planning:  install the frozen splits_final.json into
                  nnUNet_preprocessed/Dataset501_BonnFCD/ (that directory does not exist
                  until planning has run) and verify its SHA-256.

The Stage 1 draft ran these in one shot after planning, which cannot work for the first
half and silently left nnU-Net free to generate its own folds for the second.
"""
import argparse, glob, hashlib, json, os, shutil


def write_dataset_json(ds_dir, name, n_train):
    j = {"name": name,
         "channel_names": {"0": "T1w", "1": "FLAIR"},
         "labels": {"background": 0, "lesion": 1},
         "numTraining": n_train,
         "file_ending": ".nii.gz",
         "overwrite_image_reader_writer": "NibabelIOWithReorient"}
    json.dump(j, open(f"{ds_dir}/dataset.json", "w"), indent=2)
    print(f"wrote {ds_dir}/dataset.json  numTraining={n_train}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["json", "splits"], required=True)
    a = ap.parse_args()
    raw, pre = os.environ["nnUNet_raw"], os.environ["nnUNet_preprocessed"]

    if a.stage == "json":
        b = f"{raw}/Dataset501_BonnFCD"
        n_img = len(glob.glob(f"{b}/imagesTr/*_0000.nii.gz"))
        n_lbl = len(glob.glob(f"{b}/labelsTr/*.nii.gz"))
        # Bonn trains on FCD *and* HC; controls are lesion-free, so nnU-Net needs an
        # all-background label for every control or it will refuse the case.
        assert n_img == n_lbl, (f"Dataset501: {n_img} images but {n_lbl} labels - every "
                                "subject including controls needs a label file")
        write_dataset_json(b, "BonnFCD", n_img)
        i = f"{raw}/Dataset502_IDEAS"
        write_dataset_json(i, "IDEAS", len(glob.glob(f"{i}/imagesTr/*_0000.nii.gz")))
        return

    dst_dir = f"{pre}/Dataset501_BonnFCD"
    assert os.path.isdir(dst_dir), f"{dst_dir} missing - run plan_and_preprocess first"
    sha = hashlib.sha256(open("splits_final.json", "rb").read()).hexdigest()
    expect = json.load(open("splits_manifest.json"))["sha256"]
    assert sha == expect, f"splits_final.json has been modified! {sha} != {expect}"
    shutil.copy("splits_final.json", f"{dst_dir}/splits_final.json")
    back = hashlib.sha256(open(f"{dst_dir}/splits_final.json", "rb").read()).hexdigest()
    assert back == expect, "copy corrupted splits_final.json"
    s = json.load(open(f"{dst_dir}/splits_final.json"))
    print(f"splits_final.json installed at {dst_dir}, SHA-256 verified: {sha}")
    print(f"{len(s)} folds; fold 0: {len(s[0]['train'])} train / {len(s[0]['val'])} val")


if __name__ == "__main__":
    main()
