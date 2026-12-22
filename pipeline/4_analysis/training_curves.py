"""Per-epoch validation pseudo-Dice of every training run (Fig. 4a,b; Supplementary Table S3).

Input   results/runs/<run>/training_log_*.txt   nnU-Net's training log of each of the 30 runs
Output  results/source_data/training_curves_all_runs.csv   (run, epoch, validation_pseudo_dice)

A run resumed from a checkpoint has two logs; the later log's value is kept for an epoch logged twice.
Written for the public release to regenerate the file used in the paper.
"""
import csv
import re

from _common import parser

a = parser(__doc__).parse_args()
out = a.out or a.root / "results/source_data"
out.mkdir(parents=True, exist_ok=True)
ep_re = re.compile(r": Epoch (\d+)\s*$")
pd_re = re.compile(r": Pseudo dice \[(?:np\.float32\()?([-0-9.eE]+)\)?\]")
rows = []
for d in sorted(p for p in (a.root / "results/runs").iterdir() if p.is_dir()):
    curve = {}
    for log in sorted(d.glob("training_log_*.txt")):
        epoch = None
        for line in open(log, errors="replace"):
            m = ep_re.search(line.rstrip())
            if m:
                epoch = int(m.group(1))
                continue
            m = pd_re.search(line)
            if m and epoch is not None:
                curve[epoch] = round(float(m.group(1)), 4)
    for e in sorted(curve):
        rows.append([d.name, e, curve[e]])
with open(out / "training_curves_all_runs.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "epoch", "validation_pseudo_dice"])
    w.writerows(rows)
print(f"{len({r[0] for r in rows})} runs, {len(rows)} epochs -> {out / 'training_curves_all_runs.csv'}")
