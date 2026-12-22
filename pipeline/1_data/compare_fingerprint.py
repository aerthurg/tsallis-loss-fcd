#!/usr/bin/env python
"""Compare the freshly extracted dataset fingerprint against the frozen one.

This is a REPORT, not a gate. The frozen nnUNetPlans.json is reused verbatim rather
than re-derived, so the pipeline is valid even if the fingerprint moves slightly.
The purpose is to state in Methods, with numbers, how closely the rebuilt
preprocessing reproduces the tree the plan was originally derived from.
"""
import argparse, json
import numpy as np


def arr(d, k):
    return np.asarray(d[k], dtype=float) if k in d else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--frozen", required=True)
    a = ap.parse_args()
    new, old = json.load(open(a.new)), json.load(open(a.frozen))

    print(f"{'field':44s} {'max abs diff':>14s} {'max rel diff':>14s}")
    verdict = []
    for k in ("spacings", "shapes_after_crop", "median_relative_size_after_cropping"):
        x, y = arr(new, k), arr(old, k)
        if x is None or y is None or x.shape != y.shape:
            print(f"{k:44s} {'shape/key differs':>29s}")
            verdict.append((k, float("nan")))
            continue
        d = np.abs(x - y)
        rel = d / np.maximum(np.abs(y), 1e-12)
        print(f"{k:44s} {d.max():14.6g} {rel.max():14.6g}")
        verdict.append((k, float(rel.max())))

    fn, fo = new.get("foreground_intensity_properties_per_channel", {}), \
             old.get("foreground_intensity_properties_per_channel", {})
    for ch in sorted(set(fn) & set(fo)):
        for stat in ("mean", "std", "median", "percentile_00_5", "percentile_99_5"):
            if stat in fn[ch] and stat in fo[ch]:
                v, w = float(fn[ch][stat]), float(fo[ch][stat])
                rel = abs(v - w) / max(abs(w), 1e-12)
                print(f"{'ch' + ch + '.' + stat:44s} {abs(v - w):14.6g} {rel:14.6g}")
                verdict.append((f"ch{ch}.{stat}", rel))

    worst = max((v for _, v in verdict if v == v), default=float("nan"))
    print(f"\nworst relative difference across all compared fields: {worst:.3e}")
    if worst == 0:
        print("VERDICT: rebuild is bit-identical to the tree that produced the frozen plan.")
    elif worst < 1e-6:
        print("VERDICT: rebuild reproduces the original tree to floating-point tolerance.")
    else:
        print("VERDICT: rebuild differs measurably; report this figure in Methods as a")
        print("         declared deviation. The frozen plan is reused regardless.")


if __name__ == "__main__":
    main()
