"""Predictive backbones. Every backbone maps the representations of all genes to predictions
for all K conditions of a dataset in one forward pass."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import knn_adjacency, knn_hyperedges

BACKBONES = ["MLP", "AttentionPool", "GAT", "Hypergraph"]


def mlp(i, h, o, nl=2, p=0.1):
    layers = [nn.Linear(i, h), nn.ReLU(), nn.Dropout(p)]
    for _ in range(nl - 1):
        layers += [nn.Linear(h, h), nn.ReLU(), nn.Dropout(p)]
    return nn.Sequential(*layers, nn.Linear(h, o))


class MLP(nn.Module):
    def __init__(self, X, K):
        super().__init__()
        self.X = X
        self.net = mlp(X.shape[1], 256, K)

    def forward(self):
        return self.net(self.X)


class AttentionPool(nn.Module):
    """Each gene attends over the representations of all genes (multi-head attention); the
    attended context is concatenated with the gene's own projected representation."""

    def __init__(self, X, K, h=128, heads=4, p=0.1):
        super().__init__()
        self.X = X
        d = X.shape[1]
        self.q, self.k, self.v, self.own = (nn.Linear(d, h) for _ in range(4))
        self.heads, self.hd = heads, h // heads
        self.dp = nn.Dropout(p)
        self.dec = mlp(2 * h, 512, K)

    def forward(self):
        X = self.X
        N = X.shape[0]
        Q = self.q(X).view(N, self.heads, self.hd).transpose(0, 1)
        Kh = self.k(X).view(N, self.heads, self.hd).transpose(0, 1)
        V = self.v(X).view(N, self.heads, self.hd).transpose(0, 1)
        att = torch.softmax(Q @ Kh.transpose(1, 2) / (self.hd ** 0.5), dim=-1)
        ctx = (att @ V).transpose(0, 1).reshape(N, self.heads * self.hd)
        return self.dec(torch.cat([self.dp(ctx), F.relu(self.own(X))], dim=1))


class GATConv(nn.Module):
    def __init__(self, i, o, heads=4):
        super().__init__()
        self.heads, self.hd = heads, o // heads
        self.lin = nn.Linear(i, o)
        self.a_src = nn.Parameter(torch.empty(heads, self.hd))
        nn.init.xavier_uniform_(self.a_src)
        self.a_dst = nn.Parameter(torch.empty(heads, self.hd))
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, mask):
        N = x.shape[0]
        h = self.lin(x).view(N, self.heads, self.hd)
        e = F.leaky_relu((h * self.a_src).sum(-1).unsqueeze(1) + (h * self.a_dst).sum(-1).unsqueeze(0), 0.2)
        e = e.masked_fill(mask.unsqueeze(-1) == 0, float("-inf"))
        att = torch.softmax(e, dim=1)
        return torch.einsum("ijh,jhd->ihd", att, h).reshape(N, self.heads * self.hd)


class GAT(nn.Module):
    """Graph attention over the cosine kNN graph of the gene representations."""

    def __init__(self, X, K, h=128, nl=3, heads=4):
        super().__init__()
        self.X = X
        self.inp = nn.Linear(X.shape[1], h)
        self.g = nn.ModuleList([GATConv(h, h, heads=heads) for _ in range(nl)])
        self.dp = nn.Dropout(0.2)
        self.dec = mlp(h, 512, K)
        self.register_buffer("mask", (knn_adjacency(X) > 0).float())

    def forward(self):
        x = F.relu(self.inp(self.X))
        for layer in self.g:
            x = self.dp(F.relu(layer(x, self.mask)))
        return self.dec(x)


class HGNNConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.lin = nn.Linear(i, o)

    def forward(self, x, H, De_inv, Dv_inv):
        e = De_inv[:, None] * (H @ x)                 # genes -> hyperedges
        return self.lin(Dv_inv[:, None] * (H.t() @ e))  # hyperedges -> genes


class Hypergraph(nn.Module):
    """Two-stage hypergraph message passing; each hyperedge is a gene and its kNN neighbourhood."""

    def __init__(self, X, K, h=128, nl=3):
        super().__init__()
        self.X = X
        self.H, self.De_inv, self.Dv_inv = knn_hyperedges(X)
        self.inp = nn.Linear(X.shape[1], h)
        self.g = nn.ModuleList([HGNNConv(h, h) for _ in range(nl)])
        self.dp = nn.Dropout(0.2)
        self.dec = mlp(h, 512, K)

    def forward(self):
        x = F.relu(self.inp(self.X))
        for layer in self.g:
            x = self.dp(F.relu(layer(x, self.H, self.De_inv, self.Dv_inv)))
        return self.dec(x)


def build_model(name, X, K):
    return {"MLP": MLP, "AttentionPool": AttentionPool, "GAT": GAT, "Hypergraph": Hypergraph}[name](X, K)
