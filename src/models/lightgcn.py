"""LightGCN baseline (He et al., SIGIR 2020) trained with BPR loss.

* Graph: bipartite user-item graph from the TRAIN matrix only, symmetric normalization
  A_hat = D^-1/2 A D^-1/2 with A = [[0, R], [R^T, 0]].
* Propagation: E^(k+1) = A_hat E^(k), no weights, no nonlinearity.
* Final embedding = mean of layers 0..L (layer 0 included), default L = 3.
* Score = dot(user, item). Loss = BPR + L2 on the ego (layer-0) embeddings of the batch.

Cold items (no train interaction) keep only their random layer-0 embedding, so LightGCN
cannot rank them meaningfully: this is the gap the KG models are meant to close.

Usage (from 03_CODE)
  python src/models/lightgcn.py --threshold 4 --layers 3
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ graph / sampling
def build_norm_adj(train: sp.csr_matrix) -> sp.csr_matrix:
    """D^-1/2 [[0, R], [R^T, 0]] D^-1/2 for a binary (n_users, n_items) matrix."""
    R = sp.csr_matrix(train, dtype=np.float32)
    R.data[:] = 1.0
    A = sp.bmat([[None, R], [R.T, None]], format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = np.zeros_like(deg)
    nz = deg > 0
    inv[nz] = deg[nz] ** -0.5
    D = sp.diags(inv)
    return (D @ A @ D).tocsr().astype(np.float32)


def to_torch_sparse(m: sp.spmatrix, device) -> torch.Tensor:
    m = m.tocoo()
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    val = torch.from_numpy(m.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, m.shape).coalesce().to(device)


def sample_negatives(
    users: np.ndarray, pos_keys: np.ndarray, n_items: int, rng
) -> np.ndarray:
    """One uniform negative per user, resampled until it is not a train positive.
    `pos_keys` = sorted array of user * n_items + item over all train pairs."""
    neg = rng.integers(0, n_items, size=len(users))
    for _ in range(20):
        bad = np.isin(users * n_items + neg, pos_keys, assume_unique=False)
        if not bad.any():
            break
        neg[bad] = rng.integers(0, n_items, size=int(bad.sum()))
    return neg


# ------------------------------------------------------------------ model
class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.emb = nn.Embedding(n_users + n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.adj = None  # torch sparse, set by fit()
        self._final = None  # cached propagated embeddings for inference

    def propagate(self):
        x = self.emb.weight
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adj, x)
            outs.append(x)
        out = torch.stack(outs, dim=0).mean(dim=0)
        return out[: self.n_users], out[self.n_users :]

    def bpr_loss(self, u, i, j, reg):
        U, I = self.propagate()
        eu, ei, ej = U[u], I[i], I[j]
        pos, neg = (eu * ei).sum(-1), (eu * ej).sum(-1)
        loss = F.softplus(neg - pos).mean()  # = -log sigmoid(pos - neg)
        ego_u = self.emb(u)
        ego_i = self.emb(i + self.n_users)
        ego_j = self.emb(j + self.n_users)
        l2 = (ego_u.pow(2).sum() + ego_i.pow(2).sum() + ego_j.pow(2).sum()) / (
            2 * len(u)
        )
        return loss + reg * l2, loss.detach()

    @torch.no_grad()
    def refresh(self):
        self.eval()
        self._final = tuple(t.detach() for t in self.propagate())

    @torch.no_grad()
    def score_matrix(self) -> np.ndarray:
        """(n_users, n_items) scores. Train items are NOT masked: the evaluator does that."""
        if self._final is None:
            self.refresh()
        U, I = self._final
        return (U @ I.T).cpu().numpy()

    # ---- training loop
    def fit(
        self,
        train: sp.csr_matrix,
        epochs=200,
        batch_size=2048,
        lr=1e-3,
        reg=1e-4,
        eval_fn=None,
        eval_every=5,
        patience=10,
        seed=0,
        device=None,
        verbose=True,
    ):
        """eval_fn(model) -> float (higher is better, e.g. val NDCG@10). The best model
        by eval_fn is restored at the end; without eval_fn, trains for all epochs."""
        device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.to(device)
        self.adj = to_torch_sparse(build_norm_adj(train), device)
        coo = train.tocoo()
        users_all, items_all = coo.row.astype(np.int64), coo.col.astype(np.int64)
        pos_keys = np.sort(users_all * self.n_items + items_all)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        best, best_state, bad = -np.inf, None, 0
        for ep in range(1, epochs + 1):
            self.train()
            t0 = time.time()
            perm = rng.permutation(len(users_all))
            neg_all = sample_negatives(users_all, pos_keys, self.n_items, rng)
            tot, nb = 0.0, 0
            for s in range(0, len(perm), batch_size):
                b = perm[s : s + batch_size]
                u = torch.from_numpy(users_all[b]).to(device)
                i = torch.from_numpy(items_all[b]).to(device)
                j = torch.from_numpy(neg_all[b]).to(device)
                loss, bpr = self.bpr_loss(u, i, j, reg)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(bpr)
                nb += 1
            self._final = None
            msg = f"epoch {ep:3d}  bpr {tot / nb:.4f}  ({time.time() - t0:.1f}s)"
            if eval_fn is not None and ep % eval_every == 0:
                self.refresh()
                metric = eval_fn(self)
                msg += f"  val {metric:.4f}"
                if metric > best:
                    best, bad = metric, 0
                    best_state = copy.deepcopy(self.state_dict())
                else:
                    bad += 1
                if bad >= patience:
                    if verbose:
                        print(msg + "  -> early stop")
                    break
            if verbose and (eval_fn is None or ep % eval_every == 0 or ep == 1):
                print(msg, flush=True)
        if best_state is not None:
            self.load_state_dict(best_state)
        self._final = None
        self.refresh()
        return best


# ------------------------------------------------------------------ minimal eval (for early stopping)
def loo_metrics(
    scores: np.ndarray, train: sp.csr_matrix, target: np.ndarray, k: int = 10
):
    """Full-ranking leave-one-out HR@k / NDCG@k. Train items are masked.
    Replace by your evaluation.py for the reported numbers; this is only here so the
    script is runnable on its own."""
    s = scores.copy()
    r, c = train.nonzero()
    s[r, c] = -np.inf
    t = s[np.arange(len(target)), target]
    rank = (s > t[:, None]).sum(axis=1)  # 0 = best
    hr = (rank < k).mean()
    ndcg = np.where(rank < k, 1.0 / np.log2(rank + 2), 0.0).mean()
    return float(hr), float(ndcg)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .../src
    from data.data_pipeline import build_dataset
    from data.split_matrices import split_to_matrices

    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    split, _ = build_dataset(threshold=a.threshold or None)
    train, val, test = split_to_matrices(split)
    print(split.stats())
    model = LightGCN(split.n_users, split.n_items, a.dim, a.layers)
    val_fn = lambda m: loo_metrics(m.score_matrix(), train, np.asarray(split.val))[1]
    model.fit(train, epochs=a.epochs, lr=a.lr, reg=a.reg, eval_fn=val_fn, seed=a.seed)
    S = model.score_matrix()
    hr, nd = loo_metrics(S, train, np.asarray(split.test))
    print(f"TEST (quick check)  HR@10 {hr:.4f}  NDCG@10 {nd:.4f}")
