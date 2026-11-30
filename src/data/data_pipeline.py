"""Data pipeline for ML-1M: load -> implicit feedback -> leave-one-out split.

* Implicit rule: rating >= `threshold` is a positive (default 4). threshold=None keeps all ratings.
* Split: per user, sort by (timestamp, movie_id). Last = test, second-last = validation, rest = train.
* Users with fewer than 3 positives are dropped (need >=1 train, 1 val, 1 test).
* ML-1M has many identical timestamps (users rated in bursts). Ties are broken by movie_id so the
  split is deterministic. The order within a tie is arbitrary, so say so in the report.
* User/item ids are remapped to contiguous 0..n-1 (needed for embedding tables / matrices).
  The item index space is built from ALL kept interactions, so a few val/test items may never
  appear in train ("cold" items). We keep them (honest evaluation) and report how many.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def find_data_dir(start: Path | None = None) -> Path:
    """Search upward for a folder named 05_DATASETS (same trick as your notebook)."""
    cwd = start or Path.cwd()
    for p in [cwd, *cwd.parents]:
        if (p / "05_DATASETS").exists():
            return p / "05_DATASETS"
    raise FileNotFoundError("Could not find 05_DATASETS")


def load_ml1m(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        data_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        data_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    return ratings, movies


def to_implicit(ratings: pd.DataFrame, threshold: int | None = 4) -> pd.DataFrame:
    """Keep only positive interactions. threshold=None -> every rating counts as a positive."""
    out = ratings if threshold is None else ratings[ratings["rating"] >= threshold]
    return (
        out[["user_id", "movie_id", "timestamp"]]
        .drop_duplicates(["user_id", "movie_id"])
        .copy()
    )


@dataclass
class Split:
    n_users: int
    n_items: int
    train: (
        pd.DataFrame
    )  # columns: user, item (contiguous ids), ordered by time per user
    val: np.ndarray  # shape (n_users,), validation item per user
    test: np.ndarray  # shape (n_users,), test item per user
    item_ids: np.ndarray  # item_ids[i] = original movie_id of item i
    user_ids: np.ndarray  # user_ids[u] = original user_id of user u

    def stats(self) -> dict:
        train_items = set(self.train["item"].unique())
        return {
            "users": self.n_users,
            "items": self.n_items,
            "train_interactions": len(self.train),
            "density_%": 100 * len(self.train) / (self.n_users * self.n_items),
            "cold_val_items": int(sum(i not in train_items for i in self.val)),
            "cold_test_items": int(sum(i not in train_items for i in self.test)),
        }


def leave_one_out_split(interactions: pd.DataFrame, min_interactions: int = 3) -> Split:
    df = interactions.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    )

    # drop users without enough history
    counts = df.groupby("user_id")["movie_id"].transform("size")
    df = df[counts >= min_interactions].copy()
    if df.empty:
        raise ValueError("No user has enough interactions")

    # contiguous ids
    user_ids = np.sort(df["user_id"].unique())
    item_ids = np.sort(df["movie_id"].unique())
    df["user"] = np.searchsorted(user_ids, df["user_id"].to_numpy())
    df["item"] = np.searchsorted(item_ids, df["movie_id"].to_numpy())

    # rank from the end of each user's history: 0 = last, 1 = second-last
    rank_from_end = df.groupby("user").cumcount(ascending=False)
    test_rows = df[rank_from_end == 0].sort_values("user")
    val_rows = df[rank_from_end == 1].sort_values("user")
    train = df[rank_from_end >= 2][["user", "item"]].reset_index(drop=True)

    return Split(
        n_users=len(user_ids),
        n_items=len(item_ids),
        train=train,
        val=val_rows["item"].to_numpy(),
        test=test_rows["item"].to_numpy(),
        item_ids=item_ids,
        user_ids=user_ids,
    )


def build_dataset(
    data_dir: Path | None = None, threshold: int | None = 4
) -> tuple[Split, pd.DataFrame]:
    ratings, movies = load_ml1m(data_dir or find_data_dir())
    split = leave_one_out_split(to_implicit(ratings, threshold))
    return split, movies


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=4, help="0 = use all ratings")
    args = ap.parse_args()
    s, _ = build_dataset(threshold=args.threshold or None)
    for k, v in s.stats().items():
        print(f"{k:>20}: {v:.3f}" if isinstance(v, float) else f"{k:>20}: {v}")
