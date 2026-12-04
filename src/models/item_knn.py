import numpy as np
import scipy.sparse as sp


def _prune_topk(sim, k):
    """Keep, for every item j, only its k most similar items (row j of the matrix)."""
    out = np.zeros_like(sim)
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(sim.shape[0])[:, None]
    out[rows, idx] = sim[rows, idx]
    return out


class ItemKNN:
    """Item-based kNN with cosine similarity.

    score(u, j) = sum over the k nearest neighbours i of item j of  X[u, i] * cos(i, j)
    """

    def __init__(self, k=100):
        self.k = k

    def fit(self, train):
        X = sp.csr_matrix(train, dtype=np.float32)
        norm = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        norm[norm == 0] = 1.0
        Xn = X @ sp.diags(1.0 / norm)
        sim = (
            (Xn.T @ Xn).toarray().astype(np.float32)
        )  # (n_items, n_items) cosine similarity
        np.fill_diagonal(sim, 0.0)  # an item is not its own neighbour
        self.X_, self.sim_ = X, sim
        return self.set_k(self.k)

    def set_k(self, k):
        """Change the neighbourhood size without recomputing similarities (cheap k tuning)."""
        self.k = k
        self.S_ = _prune_topk(self.sim_, k)
        return self

    def score(self, users):
        return np.asarray(self.X_[users] @ self.S_.T)
