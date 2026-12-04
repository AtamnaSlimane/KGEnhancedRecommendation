import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


class BPRMF:
    """Matrix factorisation trained with the BPR loss (Rendle et al., 2009).

    score(u, i) = <p_u, q_i>. Each step takes a train pair (u, i) and a random item j the user has
    not interacted with in train, and pushes score(u, i) above score(u, j).

    fit(train, val_metric=None): if val_metric(score_fn) -> float (higher = better) is given, it is
    evaluated every `eval_every` epochs, training stops after `patience` evaluations without
    improvement, and the best weights are restored.
    """

    def __init__(
        self,
        dim=64,
        lr=1e-3,
        reg=1e-4,
        batch_size=4096,
        max_epochs=100,
        eval_every=5,
        patience=3,
        seed=0,
        device=None,
        verbose=True,
    ):
        self.dim, self.lr, self.reg, self.batch_size = dim, lr, reg, batch_size
        self.max_epochs, self.eval_every, self.patience = (
            max_epochs,
            eval_every,
            patience,
        )
        self.seed, self.verbose = seed, verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _sample_negatives(self, users, rng):
        """One random item per user that is not in that user's train set."""
        neg = rng.integers(0, self.n_items_, len(users))
        for _ in range(10):  # resample collisions
            keys = users.astype(np.int64) * self.n_items_ + neg
            idx = np.minimum(
                np.searchsorted(self.pos_keys_, keys), len(self.pos_keys_) - 1
            )
            bad = self.pos_keys_[idx] == keys
            if not bad.any():
                break
            neg[bad] = rng.integers(0, self.n_items_, bad.sum())
        return neg

    def fit(self, train, val_metric=None):
        coo = sp.coo_matrix(train)
        n_users, self.n_items_ = coo.shape
        tr_u, tr_i = coo.row, coo.col
        self.pos_keys_ = np.sort(tr_u.astype(np.int64) * self.n_items_ + tr_i)

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.U_ = nn.Embedding(n_users, self.dim).to(self.device)
        self.I_ = nn.Embedding(self.n_items_, self.dim).to(self.device)
        nn.init.normal_(self.U_.weight, std=0.1)
        nn.init.normal_(self.I_.weight, std=0.1)
        opt = torch.optim.Adam(
            list(self.U_.parameters()) + list(self.I_.parameters()), lr=self.lr
        )

        self.history_ = []  # (epoch, train loss, val metric or None)
        best, best_w, bad_evals = -np.inf, None, 0
        for epoch in range(1, self.max_epochs + 1):
            perm = rng.permutation(len(tr_u))
            total = 0.0
            for s in range(0, len(perm), self.batch_size):
                b = perm[s : s + self.batch_size]
                u, i = tr_u[b], tr_i[b]
                j = self._sample_negatives(u, rng)
                u_t, i_t, j_t = (
                    torch.as_tensor(x, device=self.device) for x in (u, i, j)
                )
                pu, qi, qj = self.U_(u_t), self.I_(i_t), self.I_(j_t)
                x_uij = (pu * qi).sum(1) - (pu * qj).sum(1)
                reg = (pu.pow(2).sum() + qi.pow(2).sum() + qj.pow(2).sum()) / len(b)
                loss = -F.logsigmoid(x_uij).mean() + self.reg * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            metric = None
            if val_metric is not None and epoch % self.eval_every == 0:
                metric = val_metric(self.score)
                if metric > best:
                    best, bad_evals = metric, 0
                    best_w = (
                        self.U_.weight.detach().clone(),
                        self.I_.weight.detach().clone(),
                    )
                else:
                    bad_evals += 1
                if self.verbose:
                    print(
                        f"epoch {epoch:>3}  loss {total / len(perm):.4f}  val metric {metric:.4f}"
                    )
            self.history_.append((epoch, total / len(perm), metric))
            if metric is not None and bad_evals >= self.patience:
                if self.verbose:
                    print("early stop")
                break
        if best_w is not None:  # back to the best-on-val epoch
            with torch.no_grad():
                self.U_.weight.copy_(best_w[0])
                self.I_.weight.copy_(best_w[1])
        return self

    def score(self, users):
        with torch.no_grad():
            u = torch.as_tensor(np.asarray(users), device=self.device)
            return (self.U_(u) @ self.I_.weight.T).cpu().numpy()
