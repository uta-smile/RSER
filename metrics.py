"""Evaluation metrics for one condition: shot-regional MAE, NID, R^2 and Spearman correlation.

Bin edges, the cell-length clipping threshold and the central support are estimated from the
training responses of the condition and then applied to the evaluated entries.
"""
import numpy as np
from scipy.stats import rankdata

import rser

N_BINS = 30        # equal-width bins over the training response range
MANY_THR = 100     # bins with >= 100 training entries are many-shot
MEDIUM_THR = 20    # 20-99 medium-shot, 1-19 few-shot, 0 zero-shot


def _pearson(a, b):
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.mean(((a - a.mean()) / sa) * ((b - b.mean()) / sb)))


def shot_regional_mae(zt, zp, ztr, n_bins=N_BINS, many_thr=MANY_THR, medium_thr=MEDIUM_THR):
    """MAE in the many-, medium- and few-shot regions and overall. Entries whose true value falls
    in a bin without training entries (zero-shot) are excluded from the regional MAEs and kept in
    the overall MAE."""
    ztr = np.asarray(ztr, float)
    zt = np.asarray(zt, float)
    zp = np.asarray(zp, float)
    lo, hi = float(ztr.min()), float(ztr.max())
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.linspace(lo, hi, n_bins + 1)
    n_b = np.bincount(np.clip(np.digitize(ztr, edges[1:-1]), 0, n_bins - 1), minlength=n_bins)
    shot = np.where(n_b >= many_thr, 2, np.where(n_b >= medium_thr, 1, np.where(n_b >= 1, 0, -1)))
    te_shot = shot[np.clip(np.digitize(zt, edges[1:-1]), 0, n_bins - 1)]
    ae = np.abs(zp - zt)
    out = {}
    for name, code in (("few", 0), ("medium", 1), ("many", 2)):
        m = te_shot == code
        out[f"MAE_{name}"] = float(ae[m].mean()) if m.sum() > 0 else np.nan
        out[f"n_{name}"] = int(m.sum())
    out["MAE_overall"] = float(ae.mean()) if len(ae) > 0 else np.nan
    out["n_zero_shot"] = int((te_shot == -1).sum())
    return out


def nid(zt, zp, c_t=None, central=None):
    """Normalized identity deviation of the smoothed response-conditioned prediction profile,
    computed on the central support (training 1st-99th percentile)."""
    if central is None:
        lo, hi = np.quantile(zt, [rser.CENTRAL_LO, rser.CENTRAL_HI])
    else:
        lo, hi = central
    cm = (zt >= lo) & (zt <= hi)
    if cm.sum() < 10:
        return np.nan
    try:
        f, u, dg = rser.prediction_profile(zt[cm], zp[cm], c_t=c_t)
        qhat = f(u)
        vbar = float(np.sum(dg * u) / np.sum(dg))
        nd = float(np.sum(dg * (qhat - u) ** 2))
        dd = float(np.sum(dg * (u - vbar) ** 2))
        return nd / dd if dd > 1e-12 else np.nan
    except Exception:
        return np.nan


def column_metrics(zt, zp, ztr=None, c_t=None, central=None):
    """All metrics for one condition. ``ztr`` are the training responses of the condition."""
    zt = np.asarray(zt, float)
    zp = np.asarray(zp, float)
    var = float(np.var(zt))
    r2 = 1.0 - float(np.mean((zp - zt) ** 2)) / var if var > 1e-12 else np.nan
    rho = _pearson(rankdata(zt), rankdata(zp)) if len(zt) >= 2 else np.nan
    shot = shot_regional_mae(zt, zp, ztr if ztr is not None else zt)
    return dict(**shot, NID=nid(zt, zp, c_t=c_t, central=central), R2=r2, Spearman=rho)


def training_reference(ztr, clip_q=0.95):
    """Clipping threshold and central support estimated from the training responses."""
    lo, hi = np.quantile(ztr, [rser.CENTRAL_LO, rser.CENTRAL_HI])
    return rser.clip_threshold(ztr, clip_q), (lo, hi)


def validation_score(Y, P, obs, VA, TR, min_tr=50, min_va=20, clip_q=0.95):
    """Checkpoint-selection criterion: negative mean of the validation many-, medium- and few-shot
    MAE, averaged over conditions (higher is better); validation R^2 breaks ties."""
    scores, r2s = [], []
    for j in range(Y.shape[1]):
        mtr = TR[:, j] & obs[:, j]
        mva = VA[:, j] & obs[:, j]
        if mva.sum() < min_va or mtr.sum() < min_tr:
            continue
        ztr = Y[mtr, j].astype(float)
        c_t, central = training_reference(ztr, clip_q)
        m = column_metrics(Y[mva, j].astype(float), P[mva, j].astype(float), ztr=ztr, c_t=c_t, central=central)
        vals = [m[k] for k in ("MAE_many", "MAE_medium", "MAE_few") if not np.isnan(m[k])]
        if vals:
            scores.append(-float(np.mean(vals)))
        if not np.isnan(m["R2"]):
            r2s.append(m["R2"])
    if not scores:
        return -np.inf, -np.inf
    return float(np.mean(scores)), (float(np.mean(r2s)) if r2s else -np.inf)
