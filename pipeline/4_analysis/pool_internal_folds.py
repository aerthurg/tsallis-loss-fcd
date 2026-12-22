"""Pool the five out-of-fold evaluations of the default model (Table 2 of the paper).

Inputs  results/tables/phase1_fold0_default.csv (fold 0) and results/tables/default_fold{1..4}.csv   (written by
        pipeline/3_evaluation/eval_internal.py, one row per validation subject)
        nnunet/res/Dataset501_BonnFCD/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_*/validation/summary.json
Outputs results/tables/default_by_fold.csv      one row per fold, including nnU-Net's own validation Dice
        results/tables/default_out_of_fold.csv   all 170 subjects, each scored by the model that did not see it

Recovered from the command run on the GPU container on 2026-12-11 (Claude Science record C759).
The script also checks that nnU-Net's summary Dice equals the sum of the patients' Dice divided by
the number of patients plus the number of controls with a false positive (the paper's Results).
"""
import csv
import json
import statistics as st

from _common import RES, parser

a = parser(__doc__).parse_args()
root = a.root
out = a.out or root / "results" / "tables"
out.mkdir(parents=True, exist_ok=True)
src = {0: "results/tables/phase1_fold0_default.csv", 1: "results/tables/default_fold1.csv", 2: "results/tables/default_fold2.csv",
       3: "results/tables/default_fold3.csv", 4: "results/tables/default_fold4.csv"}
table = [["fold", "nnunet_foreground_mean_Dice", "fcd_only_mean_DSC", "fcd_only_median_DSC", "detected", "n_fcd",
          "exact_zero_DSC", "fp_clusters_total", "hc_clean", "n_hc", "nnunet_nan_cases", "hc_with_fp_in_dice_mean"]]
allrows = []
for f, p in src.items():
    rows = list(csv.DictReader(open(root / p)))
    for r in rows:
        r["fold"] = f
    allrows += rows
    fcd = [r for r in rows if r["group"] == "fcd"]
    hc = [r for r in rows if r["group"] == "hc"]
    d = [float(r["dsc"]) for r in fcd]
    sj = json.load(open(root / RES / f"nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{f}/validation/summary.json"))
    per = [m["metrics"]["1"]["Dice"] for m in sj["metric_per_case"]]
    nnan = sum(1 for x in per if x != x)
    hcfp = len(per) - nnan - len(fcd)
    assert abs(sum(d) / (len(d) + hcfp) - sj["foreground_mean"]["Dice"]) < 1e-9, f"fold {f}: summary Dice identity fails"
    table.append([f, round(sj["foreground_mean"]["Dice"], 6), round(st.mean(d), 6), round(st.median(d), 6),
                  sum(1 for r in fcd if r["detected"] == "True"), len(fcd), sum(1 for x in d if x == 0.0),
                  sum(int(float(r["fp_clusters"])) for r in rows), sum(1 for r in hc if r["clean"] == "True"),
                  len(hc), nnan, hcfp])
csv.writer(open(out / "default_by_fold.csv", "w", newline="")).writerows(table)
w = csv.DictWriter(open(out / "default_out_of_fold.csv", "w", newline=""), fieldnames=list(allrows[0].keys()))
w.writeheader()
w.writerows(allrows)
for r in table:
    print(" | ".join(str(x) for x in r))
