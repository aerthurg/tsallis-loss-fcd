import os, sys
if os.getcwd() not in sys.path: sys.path.append(os.getcwd())
import numpy as np, power_sim as ps

def work(job):
    mdl, e, seed, parj, kf, reps = job
    rng = np.random.default_rng(seed)
    r = ps.power_cell(parj, kf, e, mdl, 85, 85, reps, rng)
    r.update(model=mdl, effect=e, reps=reps)
    return r

def boot_work(job):
    """One bootstrap draw: refit from a stratified resample, then power at every effect."""
    seed, rows, kf, effs, mdl, inner = job
    import pandas as pd
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    p = ps.fit_from_scans(df, rng=rng)
    out = []
    for e in effs:
        r = ps.power_cell(p, kf, e, mdl, 85, 85, inner, rng,
                          tests=("wil_count","condpois","wil_vol","t_log1p"))
        r.update(effect=e, draw=seed, lam_fcd=p["fcd"]["lam"], lam_hc=p["hc"]["lam"])
        out.append(r)
    return out
