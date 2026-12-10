"""Response-space quantities and the RSER sample weights.

All functions work on one condition (column) at a time: ``z`` holds the training
responses of that condition and ``resid`` the current training residuals
(prediction minus response) at the same entries.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.interpolate import BSpline

DEG = 3                      # cubic B-splines
CENTRAL_LO, CENTRAL_HI = 0.01, 0.99


@dataclass
class RSERConfig:
    alpha: float = 1.0        # mixing with uniform weights: (1 - alpha) * uniform + alpha * RSER
    clip_q: float = 0.95      # cell lengths are clipped at this quantile of the training cell lengths
    err_clip_q: float = 1.0   # error term is clipped at this quantile of its training values (1 = no clipping)
    eps_frac: float = 0.05    # error floor = eps_frac * median |residual|
    delta_frac: float = 0.05  # log-space offset = delta_frac * median |residual|
    n_knots: int = 30         # interior knots of the error-profile spline
    lam: Optional[float] = None   # spline smoothness; None = generalized cross-validation


# ----------------------------------------------------------------------------- cells

def cell_lengths(z):
    """Distinct responses u_1 < ... < u_G, their cell lengths (half the gap to the two
    neighbours, one-sided at the ends) and multiplicities. Returns (u, d, m, inv)."""
    z = np.asarray(z, float)
    u, inv, cnt = np.unique(z, return_inverse=True, return_counts=True)
    G = len(u)
    d = np.empty(G)
    if G == 1:
        d[:] = 1.0
    else:
        d[1:-1] = (u[2:] - u[:-2]) / 2.0
        d[0] = u[1] - u[0]
        d[-1] = u[-1] - u[-2]
    return u, d, cnt, inv


def clip_threshold(z, q=0.95):
    """c = q-quantile of the training cell lengths."""
    if q is None:
        return np.inf
    _, d, _, _ = cell_lengths(z)
    return float(np.quantile(d, q))


def response_cells(z, c_t=None, clip_q=0.95):
    """Clipped cell lengths min(d_g, c). ``c_t`` is used when given (evaluation passes the
    threshold estimated on the training responses); otherwise it is estimated from ``z``.
    Returns (delta_i, m_i, u, delta_g, m_g, inv)."""
    u, d, cnt, inv = cell_lengths(z)
    if c_t is None:
        c_t = clip_threshold(z, clip_q) if clip_q is not None else np.inf
    d = np.minimum(d, c_t)
    return d[inv], cnt[inv], u, d, cnt, inv


# ----------------------------------------------------------------------------- spline

def _knots(lo, hi, n_internal):
    if hi <= lo:
        hi = lo + 1e-6
    inner = np.linspace(lo, hi, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
    return np.concatenate([[lo] * (DEG + 1), inner, [hi] * (DEG + 1)])


def _basis(x, t):
    x = np.asarray(x, float)
    n = len(t) - DEG - 1
    B = np.empty((len(x), n))
    for j in range(n):
        c = np.zeros(n)
        c[j] = 1.0
        B[:, j] = BSpline(t, c, DEG, extrapolate=True)(x)
    return B


def _diff_penalty(n, order=2):
    D = np.eye(n)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D.T @ D


def pspline_fit(u, y, w, n_knots=30, lam=None):
    """Weighted penalized cubic B-spline with a second-order difference penalty.
    ``lam=None`` selects the smoothness by generalized cross-validation over 13
    log-spaced values in [1e-3, 1e3]. Returns the fitted function."""
    u = np.asarray(u, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    nk = int(min(n_knots, max(1, len(np.unique(u)) - DEG - 1)))
    t = _knots(u.min(), u.max(), nk)
    B = _basis(u, t)
    nc = B.shape[1]
    BtWB = B.T @ (w[:, None] * B)
    BtWy = B.T @ (w * y)
    Om = _diff_penalty(nc)
    I = 1e-8 * np.eye(nc)

    def solve(l):
        return np.linalg.solve(BtWB + l * Om + I, BtWy)

    if lam is None:
        best, beta = np.inf, None
        for l in np.logspace(-3, 3, 13):
            b = solve(l)
            tr = np.trace(np.linalg.solve(BtWB + l * Om + I, BtWB))
            rss = float((w * (y - B @ b) ** 2).sum())
            gcv = rss / (w.sum() * (1 - tr / len(u)) ** 2 + 1e-12)
            if gcv < best:
                best, beta = gcv, b
    else:
        beta = solve(lam)
    return lambda zz: _basis(np.asarray(zz, float), t) @ beta


# ----------------------------------------------------------------------------- error profile

def eps_floor(resid, eps_frac=0.05):
    m = float(np.median(np.abs(resid)))
    return eps_frac * m if m > 0 else eps_frac


def error_profile(z, resid, cfg: RSERConfig):
    """Smoothed error profile d(z): the per-location mean |residual| is fit in log space,
    log(e_g + delta), with a cell-length-weighted penalized spline and mapped back as
    max(exp(s(z)) - delta, 0)."""
    _, _, u, dg, _, inv = response_cells(z, clip_q=cfg.clip_q)
    ae = np.abs(np.asarray(resid, float))
    ebar = np.array([ae[inv == g].mean() for g in range(len(u))])
    med = float(np.median(ae))
    delta = cfg.delta_frac * med if med > 0 else cfg.delta_frac
    s = pspline_fit(u, np.log(ebar + delta), dg, n_knots=cfg.n_knots, lam=cfg.lam)
    return lambda zz: np.maximum(np.exp(s(zz)) - delta, 0.0)


def error_term(z, resid, cfg: RSERConfig):
    """eps + d(z) at the training entries, clipped at the err_clip_q quantile when err_clip_q < 1."""
    e = eps_floor(resid, cfg.eps_frac) + error_profile(z, resid, cfg)(np.asarray(z, float))
    return np.minimum(e, np.quantile(e, cfg.err_clip_q)) if cfg.err_clip_q < 1.0 else e


# ----------------------------------------------------------------------------- weights

def normalize(w):
    w = np.asarray(w, float)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1.0 / max(1, len(w)))


def _mix(w, alpha):
    if alpha == 1.0:
        return normalize(w)
    return normalize((1 - alpha) * normalize(np.ones(len(w))) + alpha * normalize(w))


def w_rser(z, resid, cfg: RSERConfig):
    """RSER: w ∝ (Δ / m) · [eps + d(z)]."""
    di, mi = response_cells(z, clip_q=cfg.clip_q)[:2]
    return _mix((di / mi) * error_term(z, resid, cfg), cfg.alpha)


def w_response_space_only(z, resid, cfg: RSERConfig):
    """Ablation: response-space allocation only, w ∝ Δ / m (fixed)."""
    di, mi = response_cells(z, clip_q=cfg.clip_q)[:2]
    return _mix(normalize(di / mi), cfg.alpha)


def w_error_only(z, resid, cfg: RSERConfig):
    """Ablation: smoothed error term only, w ∝ eps + d(z) (dynamic)."""
    e = eps_floor(resid, cfg.eps_frac) + error_profile(z, resid, cfg)(np.asarray(z, float))
    return _mix(e, cfg.alpha)


def w_unsmoothed_rser(z, resid, cfg: RSERConfig):
    """Ablation: raw per-entry |residual| instead of the smoothed profile, w ∝ (Δ / m) · [eps + |e|]."""
    di, mi = response_cells(z, clip_q=cfg.clip_q)[:2]
    return _mix((di / mi) * (eps_floor(resid, cfg.eps_frac) + np.abs(resid)), cfg.alpha)


# ----------------------------------------------------------------------------- evaluation profile

def prediction_profile(z_true, z_pred, c_t=None, clip_q=0.95):
    """Smoothed response-conditioned prediction profile used by NID: the per-location median
    prediction is fit with a cell-length-weighted penalized spline (smoothness by GCV).
    Returns (profile function, distinct responses u, clipped cell lengths)."""
    _, _, u, dg, _, inv = response_cells(z_true, c_t=c_t, clip_q=clip_q)
    zp = np.asarray(z_pred, float)
    med = np.array([np.median(zp[inv == g]) for g in range(len(u))])
    return pspline_fit(u, med, dg), u, dg
