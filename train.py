"""Train one backbone with one objective on one dataset and seed, then evaluate it on the test
entries.

Example:
    python train.py --data_root data --dataset berry2011 --seed 0 --backbone MLP --objective rser

Writes <out_dir>/<run>/preds.npz (test predictions), metrics.json (dataset-level metrics),
config.json and model.pt.
"""
import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

import data
import metrics
import objectives as obj
import rser
from models import BACKBONES, build_model
from objectives import ObjectiveConfig
from rser import RSERConfig

EPOCHS = 250        # maximum epochs; validation every 5 epochs, patience 8 validations
LR, WEIGHT_DECAY = 1e-3, 1e-5
MIN_TRAIN = 100     # conditions with fewer training entries keep zero weight
MIN_TEST = 40       # conditions with fewer test entries are not evaluated


def build_weights(Y, obs, TR, fn, cfg, P=None):
    """Per-condition weights over the training entries; residuals come from predictions P
    (zero when P is None)."""
    W = np.zeros_like(Y, dtype=np.float32)
    for j in range(Y.shape[1]):
        m = TR[:, j] & obs[:, j]
        nm = int(m.sum())
        if nm < MIN_TRAIN:
            continue
        y = Y[m, j].astype(float)
        resid = (P[m, j] - y) if P is not None else np.zeros(nm)
        W[m, j] = fn(y, resid, cfg).astype(np.float32)
    return W


def train(backbone, X, Y, obs, TR, VA, objective, cfg, e_warm, seed, device, Y_eval=None):
    """Full-batch training with validation-based checkpoint selection.

    Dynamic objectives (and static RSER) are trained with MSE for the first ``e_warm`` epochs;
    checkpoint selection starts at the end of the warm-up. ``Y_eval`` holds the labels used for
    validation (the clean labels when the training labels are perturbed)."""
    K = Y.shape[1]
    is_bmse = objective == "balanced_mse"
    warm = (not is_bmse) and objective in obj.WARMUP
    post_fn = None if is_bmse else obj.WEIGHTS[objective]
    E_warm = e_warm if warm else 0
    Y_eval = Y if Y_eval is None else Y_eval
    clip_q = cfg.rser.clip_q

    Yt = torch.tensor(np.nan_to_num(Y), dtype=torch.float32, device=device)
    Mt = torch.tensor(obs, dtype=torch.float32, device=device)
    TRt = torch.tensor(TR, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    model = build_model(backbone, X, K).to(device)
    params = list(model.parameters())
    log_sigma2 = None
    if is_bmse:
        log_sigma2 = obj.init_bmse_log_sigma2(Y, obs, TR, device, mult=cfg.bmse_sigma2_mult)
        if cfg.bmse_sigma2_learnable:
            params = params + [log_sigma2]
        else:
            log_sigma2.requires_grad_(False)
    opt = torch.optim.Adam(params, LR, weight_decay=WEIGHT_DECAY)

    if not is_bmse:
        init_fn = obj.WEIGHTS["mse"] if warm else post_fn
        Wt = torch.tensor(build_weights(Y, obs, TR, init_fn, cfg), device=device)

    def reweight():
        model.eval()
        with torch.no_grad():
            P = model().cpu().numpy()
        return torch.tensor(build_weights(Y, obs, TR, post_fn, cfg, P=P), device=device)

    best_score, best_r2, best_state, bad, frozen, selecting = -np.inf, -np.inf, None, 0, False, not warm
    for ep in range(EPOCHS):
        if warm:
            if ep == E_warm:
                Wt = reweight()
                frozen = objective not in obj.DYNAMIC   # static RSER keeps its first weights
            elif ep > E_warm and not frozen:
                Wt = reweight()
        model.train()
        opt.zero_grad()
        P = model()
        if is_bmse:
            loss = obj.balanced_mse_loss(P, Yt, Mt, TRt, log_sigma2, cfg.bmse_max_rows)
        else:
            w = Mt * TRt * Wt
            loss = (w * (P - Yt) ** 2).sum() / (w.sum() + 1e-9)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if ep % 5 == 0:
            if warm and ep < E_warm:
                continue
            if not selecting:
                best_score, best_r2, bad, selecting = -np.inf, -np.inf, 0, True
            model.eval()
            with torch.no_grad():
                Pv = model().cpu().numpy()
            score, r2 = metrics.validation_score(Y_eval, Pv, obs, VA, TR, clip_q=clip_q)
            if (score > best_score + 1e-4) or (abs(score - best_score) <= 1e-4 and r2 > best_r2 + 1e-6):
                best_score, best_r2, bad = score, max(r2, best_r2), 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
    if best_state is None:
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model().cpu().numpy(), best_state


def evaluate(Y, P, obs, TR, TE, clip_q):
    """Dataset-level metrics: per-condition metrics on the test entries, averaged over conditions."""
    keys = ("MAE_many", "MAE_medium", "MAE_few", "MAE_overall", "NID", "R2", "Spearman")
    acc = {k: [] for k in keys}
    counts = {k: 0 for k in ("n_many", "n_medium", "n_few", "n_zero_shot")}
    ref = {}
    for j in range(Y.shape[1]):
        mtr = TR[:, j] & obs[:, j]
        c_t = clo = chi = np.nan
        if mtr.sum() >= 50:
            ztr = Y[mtr, j].astype(float)
            c_t = rser.clip_threshold(ztr, clip_q)
            clo, chi = np.quantile(ztr, [rser.CENTRAL_LO, rser.CENTRAL_HI])
        ref[j] = (np.float32(c_t), np.float32(clo), np.float32(chi))
    for j in range(Y.shape[1]):
        mte = TE[:, j] & obs[:, j]
        t = Y[mte, j].astype(np.float32).astype(float)
        p = P[mte, j].astype(np.float32).astype(float)
        if len(t) < MIN_TEST:
            continue
        ztr = Y[TR[:, j], j]
        ztr = ztr[~np.isnan(ztr)]
        c_t, clo, chi = ref[j]
        m = metrics.column_metrics(
            t, p, ztr=ztr if len(ztr) >= 10 else None,
            c_t=float(c_t) if np.isfinite(c_t) else None,
            central=(float(clo), float(chi)) if np.isfinite(clo) and np.isfinite(chi) else None)
        for k in keys:
            if not np.isnan(m[k]):
                acc[k].append(m[k])
        for k in counts:
            counts[k] += m[k]
    out = {k: (float(np.mean(v)) if v else float("nan")) for k, v in acc.items()}
    out.update(counts)
    out["n_conditions"] = len(acc["MAE_overall"])
    return out, ref


RUN_KEYS = ("data_root", "dataset", "seed", "backbone", "objective", "embedding", "out_dir")


def config_name(args, parser):
    """Hyperparameters that differ from their defaults, e.g. 'e_warm60__rser_alpha0.3001'
    (empty for the default configuration). It names the run directory and groups the summary."""
    parts = []
    for k, v in vars(args).items():
        if k in RUN_KEYS or v == parser.get_default(k):
            continue
        parts.append(f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}")
    return "__".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--dataset", required=True, choices=data.DATASETS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbone", default="MLP", choices=BACKBONES)
    ap.add_argument("--objective", default="rser", choices=obj.OBJECTIVES)
    ap.add_argument("--embedding", default="esm", choices=data.EMBEDDINGS)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--contamination", type=float, default=0.0,
                    help="fraction of training labels replaced with isolated extreme values")
    g = ap.add_argument_group("RSER (also used by its ablations)")
    g.add_argument("--e_warm", type=int, default=220, help="MSE warm-up epochs")
    g.add_argument("--rser_alpha", type=float, default=1.0)
    g.add_argument("--clip_q", type=float, default=0.95)
    g.add_argument("--err_clip_q", type=float, default=0.8)
    g.add_argument("--eps_frac", type=float, default=0.05)
    g.add_argument("--delta_frac", type=float, default=0.05)
    g.add_argument("--n_knots", type=int, default=30)
    g.add_argument("--spline_lambda", type=float, default=None, help="default: generalized cross-validation")
    g = ap.add_argument_group("baselines")
    for f in dataclasses.fields(ObjectiveConfig):
        if f.name == "rser":
            continue
        typ = type(f.default)
        if typ is bool:
            g.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            g.add_argument(f"--{f.name}", type=typ, default=f.default)
    a = ap.parse_args()

    cfg = ObjectiveConfig(**{f.name: getattr(a, f.name) for f in dataclasses.fields(ObjectiveConfig) if f.name != "rser"})
    cfg.rser = RSERConfig(alpha=a.rser_alpha, clip_q=a.clip_q, err_clip_q=a.err_clip_q, eps_frac=a.eps_frac,
                          delta_frac=a.delta_frac, n_knots=a.n_knots, lam=a.spline_lambda)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = config_name(a, ap)
    run = f"{a.dataset}__{a.backbone}__{a.objective}__{a.embedding}__seed{a.seed}" + (f"__{config}" if config else "")
    out = os.path.join(a.out_dir, run)
    os.makedirs(out, exist_ok=True)

    genes = data.load_genes(a.data_root)
    X = torch.tensor(data.load_embedding(a.data_root, a.embedding), device=device)
    Y_all, cols = data.load_dataset(a.data_root, a.dataset)
    Y = Y_all[:, cols]
    obs = ~np.isnan(Y)
    TR, VA, TE = data.column_split(a.seed, a.dataset, len(genes), cols)
    Y_train = data.perturb_labels(Y, obs, TR, cols, a.seed, a.dataset, a.contamination) if a.contamination > 0 else Y

    t0 = time.time()
    P, state = train(a.backbone, X, Y_train, obs, TR, VA, a.objective, cfg, a.e_warm, data.model_seed(a.seed, a.dataset),
                     device, Y_eval=Y)
    torch.save(state, os.path.join(out, "model.pt"))

    res, ref = evaluate(Y, P, obs, TR, TE, a.clip_q)
    np.savez_compressed(
        os.path.join(out, "preds.npz"), gene=np.array(genes), cols=np.array(cols, dtype=np.int64),
        true=np.where(TE, Y, np.nan).astype(np.float32), pred=np.where(TE, P, np.nan).astype(np.float32))
    json.dump(dict(dataset=a.dataset, seed=a.seed, backbone=a.backbone, objective=a.objective,
                   embedding=a.embedding, contamination=a.contamination, config=config, **res), open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(dict(vars(a), elapsed_s=round(time.time() - t0, 1), device=device),
              open(os.path.join(out, "config.json"), "w"), indent=2)
    print(f"{run}: few MAE {res['MAE_few']:.4f}, overall MAE {res['MAE_overall']:.4f}, "
          f"NID {res['NID']:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
