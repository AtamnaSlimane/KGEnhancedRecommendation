"""Bridge: turn the Split from data_pipeline.py into the sparse matrices recsys_eval.py expects."""

import numpy as np
import scipy.sparse as sp


def split_to_matrices(split):
    """Return (train, val, test) as CSR matrices of shape (n_users, n_items), entries 0/1."""
    n_u, n_i = split.n_users, split.n_items
    train = sp.csr_matrix(
        (
            np.ones(len(split.train), dtype=np.float32),
            (split.train["user"].to_numpy(), split.train["item"].to_numpy()),
        ),
        shape=(n_u, n_i),
    )
    users = np.arange(n_u)  # leave-one-out: exactly one val and one test item per user
    val = sp.csr_matrix(
        (np.ones(n_u, dtype=np.float32), (users, np.asarray(split.val))),
        shape=(n_u, n_i),
    )
    test = sp.csr_matrix(
        (np.ones(n_u, dtype=np.float32), (users, np.asarray(split.test))),
        shape=(n_u, n_i),
    )
    return train, val, test
