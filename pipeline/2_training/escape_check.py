#!/usr/bin/env python
"""Escape criterion for a post hoc collapse/rescue probe. Fixed before any probe runs.

AMENDED 2026-12-05 after Phase 1 arm F (q=0.3). That arm escaped zero at epoch 4, trained to
pseudo-Dice 0.53, then collapsed abruptly at epoch 95 and stayed at exactly 0.0 for the
remaining 500+ epochs. Under the previous criterion -- end-of-probe validation Dice > 0 on a
50-epoch probe -- it would have been scored ESCAPED, and the promotion rule would then have
committed ~19 h to a configuration that does not train. Escaping and STAYING escaped are
different events and only the second one matters.

PRIMARY (used by the promotion rule), both conditions required:
  (a) SUSTAINED: every one of the final TAIL=20 logged epochs has non-zero pseudo-Dice, and
  (b) FINAL: the end-of-probe full validation over all 34 fold-0 cases gives foreground
      Dice > 0.
(b) alone is composition-independent and comparable across stock and balanced-sampler arms;
(a) alone is cheap and catches late collapse. Requiring both is deliberately conservative:
a probe that collapses in its last 20 epochs is not a rescue.

SECONDARY (diagnostic only): first escape epoch, count of non-zero epochs, peak pseudo-Dice,
and the collapse epoch if the trajectory escaped and then died. For a BALANCED-sampler arm the
mid-run pseudo-Dice is NOT comparable with a stock arm -- nnUNetTrainer.get_dataloaders builds
the train and validation loaders together, so BalancedBatchMixin swaps the validation loader
too and the balanced arms' mid-run curve is computed on a different case composition. These
fields describe the trajectory; they never decide promotion on their own.

A probe stopped by hand writes no validation folder, so its primary criterion is undefined and
it must be rerun rather than scored.
"""
import argparse, glob, json, os, re, sys

RES = os.environ.get("nnUNet_results",
                     os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "nnunet", "res"))
DS = "Dataset501_BonnFCD"
TAIL = 20


def _dice_from_summary(path):
    with open(path) as fh:
        s = json.load(fh)
    fg = s.get("foreground_mean", {})
    if "Dice" in fg:
        return float(fg["Dice"])
    means = s.get("mean", {})
    vals = [float(v["Dice"]) for k, v in means.items() if str(k) != "0" and "Dice" in v]
    return max(vals) if vals else 0.0


def check(trainer, fold=0, tail=TAIL):
    d = f"{RES}/{DS}/{trainer}__nnUNetPlans__3d_fullres/fold_{fold}"
    out = {"trainer": trainer, "fold": fold, "dir": d, "tail": tail}

    logs = sorted(glob.glob(f"{d}/training_log_*.txt"))
    vals = []
    for lg in logs:
        with open(lg, errors="replace") as fh:
            vals += [float(m) for m in
                     re.findall(r"Pseudo dice \[np\.float32\(([0-9.eE+-]+)\)\]", fh.read())]
    out["n_epochs_logged"] = len(vals)
    out["n_nonzero_epochs"] = int(sum(1 for v in vals if v != 0.0))
    out["max_pseudo_dice"] = max(vals) if vals else None
    out["first_nonzero_epoch"] = next((i for i, v in enumerate(vals) if v != 0.0), None)
    nz = [i for i, v in enumerate(vals) if v != 0.0]
    out["last_nonzero_epoch"] = nz[-1] if nz else None
    # a run that escaped and then died: non-zero somewhere, then zero to the end
    out["collapsed_after_escape"] = bool(
        nz and (len(vals) - 1 - nz[-1]) >= tail)
    out["collapse_epoch"] = (nz[-1] + 1) if out["collapsed_after_escape"] else None

    tailvals = vals[-tail:] if len(vals) >= tail else vals
    out["sustained"] = bool(len(tailvals) == tail and all(v != 0.0 for v in tailvals))

    summ = f"{d}/validation/summary.json"
    if os.path.exists(summ):
        out["final_val_dice"] = _dice_from_summary(summ)
        out["n_val_pred"] = len(glob.glob(f"{d}/validation/*.nii.gz"))
        out["final_positive"] = bool(out["final_val_dice"] > 0.0)
        out["primary_defined"] = True
        out["escaped"] = bool(out["sustained"] and out["final_positive"])
    else:
        out["primary_defined"] = False
        out["escaped"] = None          # undefined, NOT False
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tail", type=int, default=TAIL)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = check(a.trainer, a.fold, a.tail)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(r, open(a.out, "w"), indent=2)
    print(json.dumps(r, indent=2))
    print("ESCAPE=" + ("yes" if r["escaped"] else ("undefined" if r["escaped"] is None else "no")))
    sys.exit(0)
