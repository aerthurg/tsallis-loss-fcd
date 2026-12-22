# Stage 1: data

`prepare_data.sh` goes from nothing to a preprocessed nnU-Net dataset, in ten gated steps. It trains
nothing except a one-epoch smoke test.

```bash
./reproduce.sh data        # or: bash pipeline/1_data/prepare_data.sh
```

1. environment: GPU, cores, torch/CUDA/ANTs/HD-BET import check
2. `fetch_source.sh`: ds004199 (whole) and ds005602 (the 116 cohort subjects) from OpenNeuro S3
3. **gate**, `verify_source.py`: SHA-256 of all 1,272 source files against `config/manifest/transfer_manifest.csv`
4. `preprocess_symmetric.py`: ANTs N4 and rigid FLAIR-to-T1w in RAS+, the same for both datasets, `random_seed=42`
5. `skullstrip_pass.py`: HD-BET, one predictor over both cohorts, mask from T1w applied to both
   channels, labels not masked; asserts 286 volumes and lesion retention above 0.90
6. `make_hc_labels.py`, `make_dataset_json.py`: all-background labels for the 85 Bonn controls, then `dataset.json`
7. **gate**: frozen plan and split hashes as expected, `batch_dice` is `True`
8. fingerprint with `--verify_dataset_integrity`, then `compare_fingerprint.py` against the original
9. install the frozen plan and split, `nnUNetv2_preprocess`, re-verify both hashes
10. install the trainers, run the unit tests and the provenance gate, one-epoch smoke test

**The 33 IDEAS resection masks are not on OpenNeuro.** Get them from the dataset authors' figshare
record (linked from <https://sites.google.com/view/cnnp-lab/ideas-data>) and place each at
`data/source/IDEAS_DATASET/masks/<ID>/<ID>_MaskInRawData.nii.gz` first; `verify_source.py` reports
any that are missing.

Tunables: `WORKERS` (ANTs processes, default 14), `ITK_THREADS` (per worker, default 4; keep it
fixed, it is part of reproducibility), `NPROC_PRE` (default 12), `nnUNet_n_proc_DA` (default 12).

Skull-stripping comes before the fingerprint on purpose: the frozen plan's intensity normalisation
was derived from skull-stripped volumes. The pass also writes `nnunet/raw/brainmasks`, which the
external evaluation needs.

Other file: `make_splits.py` documents how the frozen split was made (it is not re-run).

Time on the machine used: download and check 25 min, ANTs about 1.6 h at 14 workers, HD-BET 1 to
1.5 h on the GPU, nnU-Net preprocessing about 3 min.
