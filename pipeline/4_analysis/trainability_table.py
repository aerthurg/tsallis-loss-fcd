"""Summarise whether each training run produced foreground (results/tables/trainability_table.csv).

Input   results/tables/trainability/*_escape.json   one file per run, written by pipeline/2_training/escape_check.py
Output  results/tables/trainability_table.csv

Recovered from the command run on the GPU container on 2026-12-10 (Claude Science record C738).
"""
import csv
import glob
import json
import re

from _common import parser

a = parser(__doc__).parse_args()
out = a.out or a.root / "results" / "tables"
out.mkdir(parents=True, exist_ok=True)
QMAP = {"03": 0.3, "05": 0.5, "07": 0.7, "10": 1.0, "15": 1.5}
rows = [["trainer", "q", "sampler", "epoch_budget", "seed", "first_nonzero_epoch", "collapse_epoch",
         "n_nonzero_epochs", "max_train_pseudo_dice", "final_val_dice", "outcome"]]
for f in sorted(glob.glob(str(a.root / "results/tables/trainability/*_escape.json"))):
    d = json.load(open(f))
    t = d["trainer"]
    m = re.search(r"q(\d\d)", t)
    q = QMAP[m.group(1)] if m else None
    samp = "balanced" if "Bal" in t else "stock"
    sm = re.search(r"_s(\d+)$", t)
    seed = sm.group(1) if sm else "unseeded"
    fne = d.get("first_nonzero_epoch")
    sus = bool(d.get("sustained", False))
    oc = "sustained" if sus else ("never escaped" if fne is None else "escaped-then-collapsed")
    rows.append([t, q if q is not None else "Dice+CE", samp, d["n_epochs_logged"], seed, fne, d.get("collapse_epoch"),
                 d.get("n_nonzero_epochs"), d.get("max_pseudo_dice"), round(d.get("final_val_dice", 0.0), 4), oc])
csv.writer(open(out / "trainability_table.csv", "w", newline="")).writerows(rows)
print(f"{len(rows) - 1} runs -> {out / 'trainability_table.csv'}")
