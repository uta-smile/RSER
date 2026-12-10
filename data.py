"""Gene representations, phenotype datasets, per-condition splits and gene graphs."""
import hashlib
import json
import os

import numpy as np
import torch

DATASETS = ["vieitez2021", "parsons2006", "ericson2008", "wong2018", "galardini2019",
            "daviskaplan2004", "brown2006", "berry2011", "leew2005", "guan2020"]
EMBEDDINGS = ["esm", "shorkie", "yorzoi"]
MAX_CONDITIONS = 100   # datasets with more conditions use a fixed random subset of 100
TEST_FRAC = 0.2
VAL_FRAC = 0.15


def _hash_seed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def split_key(dataset):
    """Key that enters the split and initialization hashes."""
    return f"paper_{dataset}"


def load_genes(data_root):
    return json.load(open(os.path.join(data_root, "genes.json")))


def load_embedding(data_root, name):
    """(n_genes, d) gene representation, standardized per feature."""
    raw = np.load(os.path.join(data_root, "embeddings", f"{name}.npy")).astype(np.float32)
    return ((raw - raw.mean(0)) / (raw.std(0) + 1e-6)).astype(np.float32)


def load_dataset(data_root, name):
    """(n_genes, K) phenotype matrix of one dataset (NaN = not observed) and the selected
    condition indices."""
    Y = np.load(os.path.join(data_root, "datasets", f"{name}.npy")).astype(np.float64)
    K = Y.shape[1]
    cols = list(range(K)) if K <= MAX_CONDITIONS else \
        list(np.random.RandomState(0).choice(K, MAX_CONDITIONS, replace=False))
    return Y, cols


def column_split(seed, dataset, n_genes, cols, test_frac=TEST_FRAC, val_frac=VAL_FRAC):
    """Independent random train/validation/test split of the genes for every condition.
    Returns three (n_genes, len(cols)) boolean masks."""
    TR = np.zeros((n_genes, len(cols)), bool)
    VA = np.zeros_like(TR)
    TE = np.zeros_like(TR)
    for j, c in enumerate(cols):
        rng = np.random.RandomState(_hash_seed(f"{seed}|v2|{split_key(dataset)}|{c}"))
        idx = np.arange(n_genes)
        rng.shuffle(idx)
        n_test = int(n_genes * test_frac)
        te_idx, rest = idx[:n_test], idx[n_test:]
        n_val = int(len(rest) * val_frac)
        TR[rest[n_val:], j] = True
        VA[rest[:n_val], j] = True
        TE[te_idx, j] = True
    return TR, VA, TE


def model_seed(seed, dataset):
    """Initialization seed; it does not depend on the training objective."""
    return _hash_seed(f"{seed}|{split_key(dataset)}|-1")


def perturb_seed(seed, dataset, col):
    return _hash_seed(f"{seed}|{split_key(dataset)}|perturb|{col}")


# ----------------------------------------------------------------------------- gene graphs

def knn_adjacency(X, k=15):
    """Symmetric, degree-normalized cosine kNN adjacency (with self-loops)."""
    X = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    n = X.shape[0]
    A = torch.zeros(n, n, device=X.device)
    for s in range(0, n, 512):
        _, idx = (X[s:s + 512] @ X.t()).topk(k + 1, dim=1)
        for r in range(idx.shape[0]):
            A[s + r, idx[r]] = 1.0
    A = ((A + A.t()) > 0).float()
    A.fill_diagonal_(1.0)
    d = A.sum(1).clamp(min=1).pow(-0.5)
    return d[:, None] * A * d[None, :]


def knn_hyperedges(X, k=15):
    """One hyperedge per gene: the gene and its k cosine nearest neighbours.
    Returns the incidence matrix H (hyperedges x genes) and inverse hyperedge / gene degrees."""
    X = X / (X.norm(dim=1, keepdim=True) + 1e-8)
    n = X.shape[0]
    H = torch.zeros(n, n, device=X.device)
    for s in range(0, n, 512):
        _, idx = (X[s:s + 512] @ X.t()).topk(k + 1, dim=1)
        for r in range(idx.shape[0]):
            H[s + r, idx[r]] = 1.0
    return H, H.sum(1).clamp(min=1).pow(-1.0), H.sum(0).clamp(min=1).pow(-1.0)


def perturb_labels(Y, obs, TR, cols, seed, dataset, contamination):
    """Replace a fraction of the training labels of every condition with isolated values
    placed 1.5-3 interquartile ranges outside the training range (stratified on each side).
    Validation and test labels are not changed."""
    Y = Y.copy()
    Y0 = Y.copy()
    for j in range(Y.shape[1]):
        m = np.where(TR[:, j] & obs[:, j])[0]
        if len(m) < 2:
            continue
        y = Y0[m, j].astype(float)
        rng = np.random.default_rng(perturb_seed(seed, dataset, int(cols[j])))
        q1, q3 = np.quantile(y, [0.25, 0.75])
        iqr = q3 - q1
        pick = rng.choice(len(m), size=max(1, int(round(contamination * len(m)))), replace=False)
        side = rng.random(len(pick)) < 0.5
        for sel, base, sgn in ((side, y.max(), 1.0), (~side, y.min(), -1.0)):
            k = int(sel.sum())
            if k == 0:
                continue
            g = 1.5 + 1.5 * (rng.permutation(k) + 0.5 + 0.5 * (rng.random(k) - 0.5)) / k
            Y[m[pick[sel]], j] = base + sgn * g * iqr
    return Y
