"""Generate the single frozen splits_final.json for Dataset501_BonnFCD.
Reproducible: pandas>=2, scikit-learn>=1.3, SEED=42. Run once; never regenerate."""
import json, hashlib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
SEED, NFOLD = 42, 5

def build(cohort_csv, out_json, out_manifest):
    df = pd.read_csv(cohort_csv, dtype={"sid": str}).sort_values("case_id").reset_index(drop=True)
    fcd = df.group == "fcd"
    # lesion-burden tertiles computed on FCD only; HC form their own stratum
    df["volter"] = "HC"
    df.loc[fcd, "volter"] = pd.qcut(df.loc[fcd, "vol_mm3"], 3,
                                    labels=["small", "med", "large"]).astype(str)
    df["strat"] = df.group + "|" + df.scanner + "|" + df.volter
    assert df.strat.value_counts().min() >= NFOLD, "a stratum is smaller than n_splits"

    df["fold"] = -1
    skf = StratifiedKFold(n_splits=NFOLD, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(skf.split(df, df.strat)):
        df.loc[df.index[va], "fold"] = k
    assert (df.fold >= 0).all()

    splits = [{"train": sorted(df.loc[df.fold != k, "case_id"]),
               "val":   sorted(df.loc[df.fold == k, "case_id"])} for k in range(NFOLD)]
    # every case is validated exactly once, and never in its own training set
    allval = [c for s in splits for c in s["val"]]
    assert sorted(allval) == sorted(df.case_id) and len(allval) == len(set(allval))
    for s in splits:
        assert not (set(s["train"]) & set(s["val"]))

    blob = json.dumps(splits, indent=2, sort_keys=True)
    open(out_json, "w").write(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    json.dump({"sha256": sha, "seed": SEED, "n_splits": NFOLD,
               "stratified_by": ["group", "scanner", "lesion_volume_tertile"],
               "grouping": "none required - one scan per subject (verified)",
               "n_cases": len(df),
               "fold_sizes": [len(s["val"]) for s in splits]},
              open(out_manifest, "w"), indent=2)
    return df, sha
