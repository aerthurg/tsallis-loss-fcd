"""Phase 2 power simulation for FCD false-positive endpoints.

Generative model is cluster-level so that both candidate endpoints -- FP cluster COUNT and
FP VOLUME (mm3) -- come from one process and are directly comparable.

Per subject in stratum s (fcd / hc):
    N_ctrl ~ Poisson(lambda_s)                    baseline FP clusters
    each cluster carries volume ~ LogNormal(mu_s, sigma_s)

Paired treatment arm, three pairing models:
    'thinning_churn' (primary) each baseline cluster survives w.p. 1 - d_thin, keeping its
                     volume; the arm additionally creates Poisson(kappa_s) fresh clusters.
                     d_thin = d_net + kappa_s/lambda_s so the NET mean reduction is d_net.
                     kappa calibrated from the clusters arms B and C create relative to A.
    'thinning'       as above with kappa = 0 (optimistic: treatment can only remove).
    'independent'    N_treat ~ Poisson(lambda_s (1 - d_net)) with fresh volumes
                     (conservative: no pairing benefit at all).
"""
import numpy as np
from scipy import stats

MAXN, MAXM = 10, 10          # per-subject cluster caps (lambda < 0.25, so P(N>10) ~ 1e-15)


def fit_from_scans(df, rng=None):
    """Fit stratum parameters from a 34-row per-case table; rng -> stratified bootstrap first."""
    out = {}
    for s in ("fcd", "hc"):
        d = df[df.group == s]
        if rng is not None:
            d = d.iloc[rng.integers(0, len(d), len(d))]
        cnt = d.fp_clusters.values.astype(float)
        vol = d.fp_vol_mm3.values.astype(float)
        lam = cnt.mean()
        ncl = cnt.sum()
        if ncl > 0:
            # per-cluster volumes: a scan's total split equally across its clusters
            per = np.concatenate([np.full(int(c), v / c) for c, v in zip(cnt, vol) if c > 0])
            per = per[per > 0]
        else:
            per = np.array([])
        if len(per) >= 2:
            lg = np.log(per); mu, sg = lg.mean(), lg.std(ddof=1)
        elif len(per) == 1:
            mu, sg = np.log(per[0]), 1.0
        else:
            mu, sg = 0.0, 1.0
        out[s] = {"lam": lam, "mu": mu, "sigma": max(sg, 1e-3)}
    return out


def simulate(par, kappa_frac, d_net, model, n_fcd, n_hc, reps, rng):
    """-> (count_c, count_t, vol_c, vol_t), each (reps, n_fcd+n_hc)."""
    blocks = []
    for s, n in (("fcd", n_fcd), ("hc", n_hc)):
        lam, mu, sg = par[s]["lam"], par[s]["mu"], par[s]["sigma"]
        Nc = rng.poisson(lam, size=(reps, n))
        np.clip(Nc, 0, MAXN, out=Nc)
        idx = np.arange(MAXN)[None, None, :]
        alive_c = idx < Nc[:, :, None]
        Vc = rng.lognormal(mu, sg, size=(reps, n, MAXN)) * alive_c
        if model == "independent":
            Nt = rng.poisson(max(lam * (1 - d_net), 0.0), size=(reps, n))
            np.clip(Nt, 0, MAXN, out=Nt)
            alive_t = idx < Nt[:, :, None]
            Vt = rng.lognormal(mu, sg, size=(reps, n, MAXN)) * alive_t
            ct, vt = Nt, Vt.sum(2)
        else:
            kf = kappa_frac if model == "thinning_churn" else 0.0
            d_thin = min(d_net + kf, 1.0)
            keep = (rng.random((reps, n, MAXN)) >= d_thin) & alive_c
            ct, vt = keep.sum(2), (Vc * keep).sum(2)
            if kf > 0:
                Nn = rng.poisson(lam * kf, size=(reps, n))
                np.clip(Nn, 0, MAXM, out=Nn)
                an = np.arange(MAXM)[None, None, :] < Nn[:, :, None]
                ct = ct + Nn
                vt = vt + (rng.lognormal(mu, sg, size=(reps, n, MAXM)) * an).sum(2)
        blocks.append((Nc, ct, Vc.sum(2), vt))
    return [np.concatenate([b[k] for b in blocks], axis=1) for k in range(4)]


def _wilcoxon_rows(xc, xt):
    p = np.ones(len(xc))
    for i in range(len(xc)):
        d = xt[i] - xc[i]
        if np.any(d != 0):
            p[i] = stats.wilcoxon(xt[i], xc[i], zero_method="wilcox",
                                  alternative="two-sided").pvalue
    return p


def _cond_poisson(cc, ct):
    """Paired Poisson model: conditional on the total, S_t ~ Binomial(S_t+S_c, 1/2) under H0."""
    st, sc = ct.sum(1), cc.sum(1)
    tot = st + sc
    p = np.ones(len(st))
    nz = tot > 0
    if nz.any():
        p[nz] = stats.binomtest and np.array(
            [stats.binomtest(int(a), int(b), 0.5).pvalue for a, b in zip(st[nz], tot[nz])])
    return p


def _paired_t_log1p(vc, vt):
    d = np.log1p(vt) - np.log1p(vc)
    m, s, n = d.mean(1), d.std(1, ddof=1), d.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / (s / np.sqrt(n))
    p = 2 * stats.t.sf(np.abs(t), n - 1)
    return np.where(np.isfinite(p), p, 1.0)


def _perm_log1p(vc, vt, n_perm, rng):
    """Sign-flip permutation on the mean paired difference of log1p volume."""
    d = np.log1p(vt) - np.log1p(vc)
    obs = np.abs(d.mean(1))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.shape[1]))
    null = np.abs(d @ signs.T) / d.shape[1]
    return (1.0 + (null >= obs[:, None]).sum(1)) / (n_perm + 1.0)


def power_cell(par, kappa_frac, d_net, model, n_fcd, n_hc, reps, rng,
               tests=("wil_count", "condpois", "wil_vol", "t_log1p", "perm_vol"),
               alpha=0.05, n_perm=499):
    cc, ct, vc, vt = simulate(par, kappa_frac, d_net, model, n_fcd, n_hc, reps, rng)
    out = {}
    if "wil_count" in tests: out["wil_count"] = (_wilcoxon_rows(cc, ct) < alpha).mean()
    if "condpois" in tests:  out["condpois"] = (_cond_poisson(cc, ct) < alpha).mean()
    if "wil_vol" in tests:   out["wil_vol"] = (_wilcoxon_rows(vc, vt) < alpha).mean()
    if "t_log1p" in tests:   out["t_log1p"] = (_paired_t_log1p(vc, vt) < alpha).mean()
    if "perm_vol" in tests:  out["perm_vol"] = (_perm_log1p(vc, vt, n_perm, rng) < alpha).mean()
    return out


def mde(effects, powers, target=0.80):
    """Smallest effect reaching `target` power, linear interpolation; nan if never reached."""
    e, p = np.asarray(effects, float), np.asarray(powers, float)
    for i in range(1, len(e)):
        if p[i - 1] < target <= p[i]:
            return e[i - 1] + (target - p[i - 1]) * (e[i] - e[i - 1]) / (p[i] - p[i - 1])
    return e[0] if len(p) and p[0] >= target else np.nan
