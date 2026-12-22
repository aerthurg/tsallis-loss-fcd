# docs/

`provenance/` holds records of the original runs. Nothing here is needed to rerun the study.

| File | Contents |
|---|---|
| `pip_freeze.txt`, `env_snapshot.txt`, `nvidia_smi.txt` | the training environment (`requirements.txt` is pinned from the first) |
| `source_trainers.md5`, `installed_trainers.md5` | MD5 of the four `nnunet_*.py` files in `pipeline/2_training/`, as written and as installed into nnU-Net for training |
| `phase1_driver.log`, `posthoc_driver.log`, `tier1_driver.log` | the timestamped start and end of every training run, written by the three training drivers; they mention paths on the rented GPU container (`/workspace/...`) |
| `fingerprint_compare.txt` | nnU-Net's dataset fingerprint after the preprocessed dataset was rebuilt from the source images, compared with the one the frozen plan was derived from (largest relative difference 0.06%) |
