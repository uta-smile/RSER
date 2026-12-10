"""Training objectives.

Every reweighting objective maps the training responses ``z`` of one condition (and the
current training residuals ``resid``) to per-entry weights that sum to 1 within the
condition. Balanced MSE is not a reweighting objective and is implemented as a loss.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

import rser
from rser import RSERConfig, normalize


@dataclass
class ObjectiveConfig:
    # LDS (Yang et al., 2021): w ∝ smoothed density ** (-gamma)
    lds_gamma: float = 0.5
    lds_bins: int = 50
    lds_sigma: float = 2.0            # Gaussian kernel width, in bins
    # SERA (Ribeiro & Moniz, 2020): relevance-weighted squared error
    sera_alpha: float = 1.0           # mixing with uniform weights
    sera_relevance: str = "quantile"  # quantile | boxplot
    sera_center_q: float = 0.5        # quantile relevance: quantile with relevance 0
    sera_coef: float = 1.5            # boxplot relevance: boxplot coefficient
    sera_tail: str = "both"           # boxplot relevance: both | low | high
    sera_skew_adjust: bool = True     # boxplot relevance: skewness-adjusted boxplot
    # DenseLoss (Steininger et al., 2021): w = max(1 - alpha * p'(y), eps)
    dl_alpha: float = 1.0
    dl_bw_mult: float = 1.0           # kernel bandwidth, in multiples of Silverman's rule
    dl_eps: float = 1e-6
    # Balanced MSE (Ren et al., 2022), batch-based Monte-Carlo form
    bmse_sigma2_mult: float = 1.0     # initial sigma^2 = training-label variance * multiplier
    bmse_sigma2_learnable: bool = True
    bmse_max_rows: int = 1024         # rows per group (the label pool of one condition)
    # RSER and its ablations
    rser: RSERConfig = field(default_factory=RSERConfig)


# ----------------------------------------------------------------------------- MSE / LDS

def w_mse(z, resid, cfg):
    return normalize(np.ones(len(z)))


def w_lds(z, resid, cfg):
    z = np.asarray(z, float)
    lo, hi = z.min(), z.max()
    nb = cfg.lds_bins
    b = np.clip(((z - lo) / (hi - lo + 1e-9) * (nb - 1)).astype(int), 0, nb - 1)
    cnt = np.bincount(b, minlength=nb).astype(float)
    h = int(np.ceil(3 * cfg.lds_sigma))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / cfg.lds_sigma) ** 2)
    k /= k.sum()
    dens = np.convolve(cnt, k, "same") + 1e-6
    return normalize(dens[b] ** (-cfg.lds_gamma))


# ----------------------------------------------------------------------------- DenseLoss

def w_denseloss(z, resid, cfg):
    """DenseLoss through the official ``denseweight`` package."""
    from denseweight import DenseWeight
    z = np.asarray(z, float)
    bw = None if cfg.dl_bw_mult == 1.0 else cfg.dl_bw_mult * 1.06 * np.std(z) * len(z) ** (-1.0 / 5.0)
    return normalize(DenseWeight(alpha=cfg.dl_alpha, bandwidth=bw, eps=cfg.dl_eps).fit(z))


# ----------------------------------------------------------------------------- SERA

def _fivenum(y):
    """R stats::fivenum (Tukey hinges)."""
    x = np.sort(y)
    n = len(x)
    n4 = np.floor((n + 3) / 2) / 2
    d = np.array([1, n4, (n + 1) / 2, n + 1 - n4, n]) - 1
    return 0.5 * (x[np.floor(d).astype(int)] + x[np.ceil(d).astype(int)])


def _boxplot_control_points(y, coef, tail, skew_adjust):
    """Control points of IRon::phi.extremes; skewness adjustment as robustbase::adjboxStats."""
    from statsmodels.stats.stattools import medcouple
    y = np.asarray(y, float)
    st = _fivenum(y)
    iqr = st[3] - st[1]
    if skew_adjust:
        mc = float(medcouple(y))
        lo, hi = ((st[1] - coef * np.exp(-4 * mc) * iqr, st[3] + coef * np.exp(3 * mc) * iqr) if mc >= 0
                  else (st[1] - coef * np.exp(-3 * mc) * iqr, st[3] + coef * np.exp(4 * mc) * iqr))
        low = (lo, 1.0) if tail in ("both", "low") else (y.min(), 0.0)
        high = (hi, 1.0) if tail in ("both", "high") else (y.max(), 0.0)
    else:
        out = (y < st[1] - coef * iqr) | (y > st[3] + coef * iqr)
        w1, w5 = (y[~out].min(), y[~out].max()) if out.any() else (st[0], st[4])
        low = (w1, 1.0) if tail in ("both", "low") and (y < w1).any() else (y.min(), 0.0)
        high = (w5, 1.0) if tail in ("both", "high") and (y > w5).any() else (y.max(), 0.0)
    return [low, (st[2], 0.0), high]


def _phi_boxplot(y, cfg):
    """Zero-slope cubic Hermite through the control points, constant outside them."""
    pts = _boxplot_control_points(y, cfg.sera_coef, cfg.sera_tail, cfg.sera_skew_adjust)
    xs = np.array([p[0] for p in pts])
    vs = np.array([p[1] for p in pts])
    phi = np.full(len(y), vs[0])
    phi[y >= xs[-1]] = vs[-1]
    for i in range(len(xs) - 1):
        if xs[i + 1] <= xs[i]:
            continue
        m = (y >= xs[i]) & (y < xs[i + 1])
        t = (y[m] - xs[i]) / (xs[i + 1] - xs[i])
        phi[m] = vs[i] + (vs[i + 1] - vs[i]) * (3 * t ** 2 - 2 * t ** 3)
    return phi


def w_sera(z, resid, cfg):
    y = np.asarray(z, float)
    if cfg.sera_relevance == "boxplot":
        phi = _phi_boxplot(y, cfg)
    else:
        # quantile relevance: control points (min, q05) -> 1, center quantile -> 0, (q95, max) -> 1
        center = np.quantile(y, cfg.sera_center_q)
        q05, q95 = np.quantile(y, [0.05, 0.95])
        xs = np.array([y.min(), q05, center, q95, y.max()])
        ys = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
        xs, idx = np.unique(xs, return_index=True)
        ys = ys[idx]
        if len(xs) < 2:
            return normalize(np.ones(len(y)))
        phi = np.clip(PchipInterpolator(xs, ys)(y), 0.0, 1.0)
    if cfg.sera_alpha == 1.0:
        return normalize(phi)
    return normalize((1 - cfg.sera_alpha) * normalize(np.ones(len(y))) + cfg.sera_alpha * normalize(phi))


# ----------------------------------------------------------------------------- registry

def _rser_family(fn):
    return lambda z, resid, cfg: fn(z, resid, cfg.rser)


WEIGHTS = {
    "mse": w_mse,
    "lds": w_lds,
    "sera": w_sera,
    "denseloss": w_denseloss,
    "rser": _rser_family(rser.w_rser),
    "static_rser": _rser_family(rser.w_rser),
    "error_only": _rser_family(rser.w_error_only),
    "response_space_only": _rser_family(rser.w_response_space_only),
    "unsmoothed_rser": _rser_family(rser.w_unsmoothed_rser),
}
OBJECTIVES = list(WEIGHTS) + ["balanced_mse"]
# Weights recomputed from the current residuals after every epoch, after an MSE warm-up.
DYNAMIC = {"rser", "error_only", "unsmoothed_rser"}
# Objectives trained with MSE for the first e_warm epochs. static_rser computes its weights
# once at the end of the warm-up and keeps them fixed.
WARMUP = DYNAMIC | {"static_rser"}


# ----------------------------------------------------------------------------- Balanced MSE

def init_bmse_log_sigma2(Y, obs, TR, device, mult=1.0):
    """One sigma^2 per condition, initialized to the variance of its training labels times ``mult``."""
    K = Y.shape[1]
    v = np.ones(K, dtype=np.float32)
    for j in range(K):
        m = TR[:, j] & obs[:, j]
        if m.sum() >= 2:
            v[j] = max(float(np.var(Y[m, j])) * mult, 1e-6)
    return torch.nn.Parameter(torch.tensor(np.log(v), dtype=torch.float32, device=device))


def balanced_mse_loss(P, Y, M, TR, log_sigma2, max_rows):
    """Balanced MSE, batch-based Monte-Carlo form: for each condition, a softmax cross-entropy
    over its training labels with the entry's own label as the positive class. Conditions with
    more than ``max_rows`` training entries use a random subset of that size in every epoch.
    The loss is averaged over conditions."""
    total, n_cols = P.new_zeros(()), 0
    for j in range(P.shape[1]):
        m = (TR[:, j] > 0.5) & (M[:, j] > 0.5)
        idx = m.nonzero(as_tuple=True)[0]
        n = idx.numel()
        if n < 2:
            continue
        if n > max_rows:
            idx = idx[torch.randperm(n, device=idx.device)[:max_rows]]
            n = max_rows
        pred, y = P[idx, j], Y[idx, j]
        sigma2 = torch.exp(log_sigma2[j]).clamp_min(1e-4)
        logits = -((pred.unsqueeze(1) - y.unsqueeze(0)) ** 2) / (2 * sigma2)
        total = total + torch.nn.functional.cross_entropy(logits, torch.arange(n, device=idx.device))
        n_cols += 1
    return total / max(n_cols, 1)
