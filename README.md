# nnU-Net for focal cortical dysplasia type II: internal and external validation

Code and per-subject results for the article

> Gonsales da Silva A, Alvim MKM, Pimentel-Silva LR, Casseb RF, de Campos BM, Gomes BD, Cendes F.
> **nnU-Net detects focal cortical dysplasia type II with high specificity but limited sensitivity in
> internal and external validation.** Submitted to *Scientific Reports* (2026).

Trained models and predictions: <https://huggingface.co/aerthurg/tsallis-loss-fcd>.

## The study in one paragraph

We trained the default 3D nnU-Net v2 (T1w + FLAIR) on all 170 subjects of the public Bonn dataset
(85 patients with FCD type II, 85 healthy controls) with five-fold cross-validation, then applied the
five fold models, unchanged, to an external cohort from another scanner vendor (IDEAS: 33 patients,
83 controls) whose reference standard is the post-surgical resection cavity. Out of fold, the model
detected 58 of 85 lesions (68%) and 80 of 85 controls had no false positive (94%). Externally, 19 of
33 lesions (58%) were detected, 78 of 83 controls had no false positive (94%), and one predicted
cluster in the 33 patients lay outside a resection cavity. A pre-specified ablation replacing
cross-entropy with Tsallis losses (q = 0.3, 0.5, 0.7, 1.0, 1.5) gave no benefit; losses with q < 1
mostly failed to train. The preprocessing, network plan and data split were frozen before training,
and the rules are summarised under
[Protocol in brief](#protocol-in-brief).

## Protocol in brief

The rules below were written down before the results they govern. This is a summary; the protocol was
not lodged with a public registry.

**Design**

| | Phase 1: choose the loss | Phase 2: test the chosen model |
|---|---|---|
| Data | Bonn, fold 0 (17 patients, 17 controls) | Bonn, all five folds; then IDEAS, used only for testing |
| Models | default loss and Tsallis q = 1.0, 1.5, 0.7, 0.5, 0.3, 1,000 epochs each | the model selected in Phase 1 |
| Main measure | detection sensitivity at 1 false positive per scan (FROC curve) | false-positive clusters per scan at threshold 0.5 (on IDEAS, clusters outside the resection cavity) |

Fixed for every model: the data split, the network plan, the preprocessing, threshold 0.5 and no
post-processing.

**Selection rule**

1. Only q = 0.7, 0.5 and 0.3 could be selected; q = 1.0 and q = 1.5 were controls.
2. To qualify, a model had to train stably (no invalid loss, best validation Dice at least 90% of the
   default's) and detect no more than 5 percentage points fewer lesions than the default.
3. The best qualifying model would advance together with the default.
4. If some trained stably but none met the detection limit, the best of them would advance and the
   failure would be reported.
5. If none trained stably, the default would advance alone and the result be reported as negative.
   **This is what happened.**

**Changes made during the study**

| Change | When and why |
|---|---|
| `batch_dice` set to `True` for every model | before Phase 1; the earlier epoch-length comparison used nnU-Net's default |
| Screening measure changed from false positives at threshold 0.5 to the FROC measure above | after three models had been scored (6, 8 and 3 false positives in 34 scans, too few to rank them), before any FROC curve was computed |
| Selection limited to q < 1 | after q = 1.5 led the provisional ranking and q = 0.7 had failed to train; q = 1.0 and 1.5 had been named as controls before training |
| Post hoc runs lengthened from 50 to 200 epochs, and required to predict foreground in each of the last 20 epochs | after the q = 0.3 model predicted foreground until epoch 94 and then stopped, before these runs started |

**Subgroup analyses** are all exploratory. Histological subtype, surgical outcome and scanner were named
in the protocol; the rule for clinical MRI diagnosis was written during Phase 2, before those results
were computed; lesion volume, FLAIR acquisition and the two subgroup tests were added after the results
were known.

## Quick start

```bash
git clone https://github.com/aerthurg/tsallis-loss-fcd.git && cd tsallis-loss-fcd
./reproduce.sh                   # lists the stages
./reproduce.sh analysis          # rebuild every table from the stored results (no GPU)
DRY_RUN=1 ./reproduce.sh all     # print every command of the full rerun without running anything
./reproduce.sh test              # unit tests (skips those whose requirements are missing)
```

## Repository map

```
.
├── README.md                  this file
├── reproduce.sh               one entry point: data | train | evaluate | analysis | all | test
├── requirements.txt           GPU environment used for training (pinned)
├── requirements-analysis.txt  CPU environment for the tables and figures
├── pyproject.toml             settings of the test runner and the linter
├── LICENSE, CITATION.cff
├── config/                    fixed inputs: the data split, the network plan, the cohort tables,
│                              checksums of the source files
├── pipeline/                  the code, one folder per stage (each has a README)
│   ├── 1_data/                download, integrity check, preprocessing, nnU-Net set-up
│   ├── 2_training/            Tsallis losses and trainers, the three training drivers
│   ├── 3_evaluation/          per-subject metrics, FROC, IDEAS inference
│   ├── 4_analysis/            derived tables, supplementary tables, figures
│   ├── tests/                 unit tests (pytest)
│   ├── extras/                scripts used once during the study that no stage runs
│   └── paths.sh               where every script reads and writes
├── results/                   what the pipeline produced (see results/README.md)
│   ├── tables/                per-subject and derived tables
│   ├── supplementary_tables/  the data of Supplementary Tables S1 to S7
│   ├── source_data/           the data behind the figures
│   └── runs/                  per training run: nnU-Net log and validation summary
├── tools/                     upload to and download from Hugging Face
└── docs/provenance/           the training environment and the driver logs of the original runs
```

Not in this repository, by design (see `.gitignore`):

- the MRI data (`data/`), which come from OpenNeuro, and the nnU-Net working tree (`nnunet/`),
  which the pipeline rebuilds;
- the trained weights and predictions, which are on Hugging Face;
- the manuscript (`paper/`), which will be added when the article is published. Until then, stage 4
  rebuilds the tables and figures and skips the PDF.

Every script finds the repository from its own location, so it can be cloned anywhere. To keep the
large nnU-Net folders on another disk, set `nnUNet_raw`, `nnUNet_preprocessed` or `nnUNet_results`
(and `FCD_SRC` for the downloaded data) before running a stage; `pipeline/paths.sh` lists them all.

## Requirements

| Route | Hardware | Software |
|---|---|---|
| A. Rebuild the tables and figures | any computer | Python 3.11+, `requirements-analysis.txt` |
| B. Full rerun | NVIDIA GPU with 24 GB (RTX 3090 used), 12+ CPU cores, about 150 GB disk | Python 3.12, PyTorch 2.14 (CUDA 13.0), `requirements.txt`, AWS CLI for OpenNeuro |

## Route A: rebuild the tables and figures (no GPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt

# optional, needed only for Table 2 pooling and for the figures
bash tools/download_from_huggingface.sh --default-only       # about 3.9 GB

./reproduce.sh analysis
```

This regenerates the derived tables in `results/tables/` and the supplementary tables in
`results/supplementary_tables/`, and skips (with a message) any step whose inputs you have not
downloaded. Every per-subject table it starts from is already in `results/tables/`.

The figures show MRI slices, so they also need the preprocessed images in `nnunet/raw/`, which are
not redistributed: run stage 1 of Route B to create them (about 3 hours; the HD-BET brain
extraction runs on a GPU).

## Route B: rerun the study from the source data

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

**Before stage 1, get the IDEAS resection masks.** The 33 masks are not on OpenNeuro: download them
from the authors' figshare record, linked from <https://sites.google.com/view/cnnp-lab/ideas-data>,
and place each at `data/source/IDEAS_DATASET/masks/<ID>/<ID>_MaskInRawData.nii.gz`.

| Stage | Command | What it does | Time (RTX 3090) |
|---|---|---|---|
| 1 | `./reproduce.sh data` | downloads Bonn ([ds004199](https://doi.org/10.18112/openneuro.ds004199.v1.0.6)) and the 116 IDEAS subjects ([ds005602](https://doi.org/10.18112/openneuro.ds005602.v1.0.0)), checks every file's SHA-256, runs N4, FLAIR-to-T1w registration and HD-BET, installs the frozen plan and split and the custom trainers, runs the unit tests and a one-epoch smoke test | about 3 h plus download |
| 2 | `./reproduce.sh train` | Phase 1 (default loss and five Tsallis losses on fold 0), the post hoc runs, and the default model on folds 1 to 4: 30 runs, 14,800 epochs | about 235 GPU-hours |
| 3 | `./reproduce.sh evaluate` | per-subject metrics for every model, the Phase 1 screening FROC, and the five-model ensemble on IDEAS with test-time mirroring | not recorded |
| 4 | `./reproduce.sh analysis` | Route A | minutes |

Each stage checks that the previous one finished, skips any training run that is already complete
and resumes an interrupted one. The details of each stage are in `pipeline/README.md` and in the
README of its folder. The split is never regenerated; `pipeline/1_data/make_splits.py` documents
how it was made (seed 42). The 30 runs, their seeds and outcomes are listed in
`results/supplementary_tables/table_S3_all_training_runs.csv`.

## Where each result in the paper comes from

| Paper | Source file | Produced by |
|---|---|---|
| Table 1, cohort numbers | `config/cohort/cohort_{bonn,ideas}.csv` | built from the OpenNeuro metadata before training |
| Table 2, Fig. 2 | `results/tables/default_out_of_fold.csv`, `default_by_fold.csv` | `pipeline/3_evaluation/eval_internal.py`, then `pipeline/4_analysis/pool_internal_folds.py` |
| Table 3, Fig. 3b | `results/tables/ideas_external.csv` | `pipeline/3_evaluation/eval_external.py` |
| Table 4 | `results/tables/phase1_fold0_*.csv`, `posthoc_fold0_tsallis_q0.3_balanced.csv` | `pipeline/3_evaluation/eval_internal.py` |
| Fig. 3a (FROC) | `results/source_data/froc_points_*.csv` | `pipeline/3_evaluation/froc_curves.py` |
| Fig. 4a,b | `results/source_data/training_curves_all_runs.csv` | `pipeline/4_analysis/training_curves.py` |
| Fig. 4c | `results/tables/gradient_curves.csv` | `pipeline/4_analysis/gradient_curves.py` |
| Supplementary Tables S1 to S5 | `results/supplementary_tables/table_S1` to `table_S5b` | `pipeline/4_analysis/supplementary_tables.py` |
| Supplementary Tables S4c, S6, S7 | `results/supplementary_tables/table_S4c`, `S6`, `S7` | `pipeline/4_analysis/supplementary_tables_s4c_s6_s7.py` |
| All figures | drawn to `paper/figures/` | `pipeline/4_analysis/make_figures.py` |

## Licences and data

- Code and documentation of this study: MIT (`LICENSE`).
- Bonn presurgical MRI dataset (Schuch et al., *Sci. Data* 2023): OpenNeuro ds004199, CC0.
- IDEAS (Taylor et al., *Epilepsia* 2025): OpenNeuro ds005602, CC0; resection masks distributed by
  the dataset's authors on figshare under the terms stated there.
- nnU-Net v2 (Isensee et al., *Nat. Methods* 2021), HD-BET and ANTsPy are used as published, under
  their own licences.
- The trained models are for research only and are not a medical device.

## Citation and contact

Cite the article (see `CITATION.cff`). Questions: Arthur Gonsales da Silva, a257073@dac.unicamp.br.
