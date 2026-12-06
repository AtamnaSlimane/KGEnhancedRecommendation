"""Full-ranking evaluation for recommender systems.

Every user is ranked against ALL items. Items the user already interacted with
(train, plus optional validation) are masked out, so no sampled negatives are used.

Metrics (for each K):
  recall@K    hits in top-K / number of test items of the user
  ndcg@K      binary-relevance nDCG, IDCG uses min(K, #test items) ideal hits
  coverage@K  distinct items recommended to anyone / catalog size
  avg_pop@K   mean train-popularity (interaction count) of recommended items
Recall and nDCG are averaged over users that have at least one test item.
"""

# 1. IMPORTS

import numpy as np
import scipy.sparse as sp   # sparse matrices for train / test


# 2. EVALUATION FUNCTION


def evaluate_ranking(
    score_fn, train, test, ks=(10, 20), extra_mask=(), batch_size=512, item_pop=None
):
    """
    score_fn(user_ids: np.ndarray) -> array (len(user_ids), n_items) of scores
        (higher = better). Wrap your model in this; e.g. lambda u: S[u].
    train, test: sparse (n_users, n_items) interaction matrices.
    extra_mask: further matrices to mask (e.g. validation interactions when
        scoring on test).
    item_pop: popularity per item; defaults to train interaction counts.
    """
    # --- setup ---
    train = sp.csr_matrix(train)
    test = sp.csr_matrix(test)
    n_users, n_items = train.shape
    kmax = max(ks)
    assert kmax <= n_items, "K larger than the catalog"
    # all matrices whose items must be hidden from the ranking
    masks = [train] + [sp.csr_matrix(m) for m in extra_mask]
    # popularity of each item = how many users interacted with it in train
    if item_pop is None:
        item_pop = np.asarray((train > 0).sum(axis=0)).ravel()
    item_pop = np.asarray(item_pop, dtype=np.float64)

    # nDCG pieces: discount per rank, and the ideal DCG for 1, 2, 3... hits
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))  # rank r (0-based) -> 1/log2(r+2)
    idcg_cum = np.cumsum(discounts)  # idcg_cum[m-1] = ideal DCG with m hits

    # only evaluate users that have a test item
    users = np.flatnonzero(np.diff(test.indptr) > 0)  # users with >=1 test item
    # running totals for every K, and which items were recommended at least once
    sums = {k: {"recall": 0.0, "ndcg": 0.0, "pop": 0.0, "n_rec": 0} for k in ks}
    covered = {k: np.zeros(n_items, dtype=bool) for k in ks}

    # --- main loop: process users in batches to save memory ---
    for start in range(0, len(users), batch_size):
        u = users[start : start + batch_size]
        B = len(u)
        scores = np.array(score_fn(u), dtype=np.float64)  # copy, safe to modify
        assert scores.shape == (B, n_items)

        # mark train (and extra) items, then give them -inf so they never get recommended
        masked = np.zeros((B, n_items), dtype=bool)
        for m in masks:
            coo = m[u].tocoo()
            masked[coo.row, coo.col] = True
        scores[masked] = -np.inf

        # test items of these users (True/False matrix)
        test_b = (test[u] > 0).toarray() & ~masked  # a masked item can never be a hit
        n_pos = test_b.sum(axis=1)

        # take the top kmax items fast (argpartition), then sort only those
        top = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
        top_sc = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_sc, axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        # valid = real recommendation (not a masked -inf item)
        valid = np.isfinite(np.take_along_axis(top_sc, order, axis=1))
        # hits[i, r] = True if the item at rank r is a test item of user i
        hits = np.take_along_axis(test_b, top, axis=1) & valid

        keep = n_pos > 0  # all test items may have been masked
        # compute the metrics for each K
        for k in ks:
            h = hits[:, :k]
            v = valid[:, :k]
            t = top[:, :k]
            with np.errstate(divide="ignore", invalid="ignore"):
                recall = h.sum(axis=1) / n_pos
                dcg = (h * discounts[:k]).sum(axis=1)
                idcg = idcg_cum[np.minimum(n_pos, k) - 1]
                ndcg = dcg / idcg
            # add this batch to the totals
            sums[k]["recall"] += recall[keep].sum()
            sums[k]["ndcg"] += ndcg[keep].sum()
            sums[k]["pop"] += item_pop[t[v]].sum()
            sums[k]["n_rec"] += v.sum()
            covered[k][t[v]] = True

    # --- final averages ---
    n_eval = int((np.diff(test.indptr) > 0).sum())
    out = {"n_users_evaluated": n_eval}
    for k in ks:
        out[f"recall@{k}"] = sums[k]["recall"] / n_eval
        out[f"ndcg@{k}"] = sums[k]["ndcg"] / n_eval
        out[f"coverage@{k}"] = covered[k].sum() / n_items
        out[f"avg_pop@{k}"] = sums[k]["pop"] / max(sums[k]["n_rec"], 1)
    return out
