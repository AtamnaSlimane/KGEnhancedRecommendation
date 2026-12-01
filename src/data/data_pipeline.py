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

# 1. IMPORTS

from dataclasses import dataclass  # lightweight container for the split
from pathlib import Path           # OS-independent file paths

import numpy as np                 # arrays and id remapping
import pandas as pd                # tabular data handling


# 2. LOCATING AND LOADING THE RAW DATA

def find_data_dir(start: Path | None = None) -> Path:
    """Search upward for a folder named 05_DATASETS (same trick as your notebook)."""
    # Start from the given folder, or from the current working directory
    cwd = start or Path.cwd()
    # Check the folder itself, then each parent, until 05_DATASETS is found
    for p in [cwd, *cwd.parents]:
        if (p / "05_DATASETS").exists():
            return p / "05_DATASETS"
    raise FileNotFoundError("Could not find 05_DATASETS")


def load_ml1m(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the MovieLens 1M ratings and movies files into two dataframes."""
    # The .dat files have no header and use the multi-character separator "::",
    # which requires the python parser engine. latin-1 avoids decoding errors
    # on movie titles that contain non-UTF-8 characters.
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


# 3. IMPLICIT FEEDBACK

def to_implicit(ratings: pd.DataFrame, threshold: int | None = 4) -> pd.DataFrame:
    """Keep only positive interactions. threshold=None -> every rating counts as a positive."""
    # Keep ratings >= threshold (or everything if no threshold is given)
    out = ratings if threshold is None else ratings[ratings["rating"] >= threshold]
    # Drop the rating value (only "user interacted with movie" matters now),
    # remove duplicate (user, movie) pairs, and return an independent copy
    return (
        out[["user_id", "movie_id", "timestamp"]]
        .drop_duplicates(["user_id", "movie_id"])
        .copy()
    )


# 4. SPLIT CONTAINER

@dataclass
class Split:
    """Everything a model needs: sizes, train pairs, held-out items, id mappings."""

    n_users: int  # number of users kept after filtering
    n_items: int  # number of distinct items kept
    train: (
        pd.DataFrame
    )  # columns: user, item (contiguous ids), ordered by time per user
    val: np.ndarray  # shape (n_users,), validation item per user
    test: np.ndarray  # shape (n_users,), test item per user
    item_ids: np.ndarray  # item_ids[i] = original movie_id of item i
    user_ids: np.ndarray  # user_ids[u] = original user_id of user u

    def stats(self) -> dict:
        """Summary numbers used to validate the split (size, density, cold items)."""
        # Items that appear at least once in training
        train_items = set(self.train["item"].unique())
        return {
            "users": self.n_users,
            "items": self.n_items,
            "train_interactions": len(self.train),
            # Density = filled cells / all cells of the user-item matrix, in percent
            "density_%": 100 * len(self.train) / (self.n_users * self.n_items),
            # Cold items: held-out items never seen during training
            "cold_val_items": int(sum(i not in train_items for i in self.val)),
            "cold_test_items": int(sum(i not in train_items for i in self.test)),
        }


# 5. LEAVE-ONE-OUT SPLIT

def leave_one_out_split(interactions: pd.DataFrame, min_interactions: int = 3) -> Split:
    """Per user: last interaction -> test, second-last -> validation, rest -> train."""
    # Sort chronologically per user. Ties on timestamp are broken by movie_id
    # so the split is deterministic; mergesort is a stable sort.
    df = interactions.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    )

    # --- Step 1: drop users without enough history ---
    # Each user needs at least 1 train, 1 validation and 1 test interaction
    counts = df.groupby("user_id")["movie_id"].transform("size")
    df = df[counts >= min_interactions].copy()
    if df.empty:
        raise ValueError("No user has enough interactions")

    # --- Step 2: remap ids to contiguous integers ---
    # Original ids have gaps; embedding tables and matrices need 0..n-1.
    # searchsorted on the sorted unique ids gives each id its position.
    user_ids = np.sort(df["user_id"].unique())
    item_ids = np.sort(df["movie_id"].unique())
    df["user"] = np.searchsorted(user_ids, df["user_id"].to_numpy())
    df["item"] = np.searchsorted(item_ids, df["movie_id"].to_numpy())

    # --- Step 3: split by position from the end of each user's history ---
    # rank from the end of each user's history: 0 = last, 1 = second-last
    rank_from_end = df.groupby("user").cumcount(ascending=False)
    # Sorting by user makes val[u] / test[u] line up with user id u
    test_rows = df[rank_from_end == 0].sort_values("user")
    val_rows = df[rank_from_end == 1].sort_values("user")
    # Everything older than the last two interactions is training data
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


# 6. END-TO-END ENTRY POINT

def build_dataset(
    data_dir: Path | None = None, threshold: int | None = 4
) -> tuple[Split, pd.DataFrame]:
    """Run the full pipeline: load -> implicit feedback -> split. Returns (split, movies)."""
    # If no folder is given, look for 05_DATASETS automatically
    ratings, movies = load_ml1m(data_dir or find_data_dir())
    split = leave_one_out_split(to_implicit(ratings, threshold))
    return split, movies


# 7. COMMAND-LINE USAGE

# Example: python data_pipeline.py --threshold 4
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=4, help="0 = use all ratings")
    args = ap.parse_args()
    # `args.threshold or None` turns 0 into None (= keep all ratings)
    s, _ = build_dataset(threshold=args.threshold or None)
    # Print each statistic; floats get 3 decimals
    for k, v in s.stats().items():
        print(f"{k:>20}: {v:.3f}" if isinstance(v, float) else f"{k:>20}: {v}")
