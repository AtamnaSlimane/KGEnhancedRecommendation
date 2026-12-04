import numpy as np
import scipy.sparse as sp


class Popularity:
    """Scores every item by its number of train interactions (same ranking for every user)."""

    def fit(self, train):
        self.pop_ = (
            np.asarray(sp.csr_matrix(train).sum(axis=0)).ravel().astype(np.float32)
        )
        return self

    def score(self, users):
        """(len(users), n_items) scores; higher = better."""
        return np.broadcast_to(self.pop_, (len(users), self.pop_.shape[0]))
