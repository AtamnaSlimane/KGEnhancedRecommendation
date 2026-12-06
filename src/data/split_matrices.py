"""Bridge: turn the Split from data_pipeline.py into the sparse matrices recsys_eval.py expects."""

# 1. IMPORTS

import numpy as np
import scipy.sparse as sp   # sparse matrices (most of the user-item matrix is zeros)


# 2. SPLIT -> MATRICES

def split_to_matrices(split):
    """Return (train, val, test) as CSR matrices of shape (n_users, n_items), entries 0/1."""
    n_u, n_i = split.n_users, split.n_items

    # train: a 1 at (user, item) for every training interaction (a user can have many)
    train = sp.csr_matrix(
        (
            np.ones(len(split.train), dtype=np.float32),
            (split.train["user"].to_numpy(), split.train["item"].to_numpy()),
        ),
        shape=(n_u, n_i),
    )

    # row index of each user (0..n_users-1), same order as split.val / split.test
    users = np.arange(n_u)  # leave-one-out: exactly one val and one test item per user

    # val: one 1 per user, at that user's validation item
    val = sp.csr_matrix(
        (np.ones(n_u, dtype=np.float32), (users, np.asarray(split.val))),
        shape=(n_u, n_i),
    )

    # test: one 1 per user, at that user's test item
    test = sp.csr_matrix(
        (np.ones(n_u, dtype=np.float32), (users, np.asarray(split.test))),
        shape=(n_u, n_i),
    )
    return train, val, test
