"""Export everything the Streamlit demo needs (run once, from the notebook).

Writes <out_dir>/recs.npz  (top-K lists + rank of the held-out item, per model)
       <out_dir>/meta.pkl  (titles, KG triples, entity names, user histories, ...)
The app then needs only numpy + streamlit; no model code and no PyTorch.
"""

import pathlib
import pickle

import numpy as np
import pandas as pd


def export_demo(
    out_dir,
    scores_npz,
    models,
    train,
    val,
    test,
    titles,
    kg_triples,
    rel,
    entity_names_tsv,
    n_items,
    user_ids=None,
    topk=20,
):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # one .npz path or a list of them (e.g. LightGCN scores are saved separately)
    paths = [scores_npz] if isinstance(scores_npz, (str, pathlib.Path)) else scores_npz
    S = {}
    for p in paths:
        with np.load(p) as z:
            S.update({n: z[n] for n in z.files if n in models})
    missing = [n for n in models if n not in S]
    if missing:
        raise KeyError(f"no scores for {missing} in {[str(p) for p in paths]}")
    seen = (train + val).tocsr()  # history at test time
    test_item = np.asarray(test.argmax(1)).ravel()
    n_users = train.shape[0]
    rows, cols = seen.nonzero()

    arrays = {}
    for k, name in enumerate(models):
        sc = np.array(S[name], dtype=np.float32)
        if sc.shape != train.shape:
            raise ValueError(f"{name}: scores are {sc.shape}, expected {train.shape}")
        sc[rows, cols] = -np.inf  # never recommend seen items
        top = np.argpartition(-sc, topk, axis=1)[:, :topk]
        order = np.argsort(-np.take_along_axis(sc, top, 1), axis=1)
        arrays[f"top_{k}"] = np.take_along_axis(top, order, 1).astype(np.int32)
        t = sc[np.arange(n_users), test_item]
        arrays[f"rank_{k}"] = (
            (sc > t[:, None]).sum(1).astype(np.int32)
        )  # 0-based rank of held-out item
        hit = arrays[f"rank_{k}"] < 10  # should match the test recall@10 in your table
        print(f"  exported {name:<16} test recall@10 = {hit.mean():.4f}")
    np.savez_compressed(out / "recs.npz", **arrays)

    # entity names: tab-separated, no header: id, type, name (movies have an empty name)
    en = pd.read_csv(
        entity_names_tsv,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["id", "type", "name"],
        dtype=str,
    )
    en["id"] = pd.to_numeric(en["id"], errors="coerce")
    en = en.dropna(subset=["id"])
    ent_name, ent_type = {}, {}
    for i, t, n in en.itertuples(index=False):
        i = int(i)
        ent_type[i] = t
        if i >= n_items:
            ent_name[i] = n if isinstance(n, str) and n.strip() else f"{t} {i}"

    meta = {
        "models": list(models),
        "n_items": int(n_items),
        "titles": list(titles),
        "pop": np.asarray(train.sum(0)).ravel().astype(np.int32),
        "kg_triples": np.asarray(kg_triples, dtype=np.int32),
        "rel": {str(k): int(v) for k, v in rel.items()},
        "ent_name": ent_name,
        "ent_type": ent_type,
        "hist_indptr": seen.indptr.astype(np.int64),
        "hist_indices": seen.indices.astype(np.int32),
        "test_item": test_item.astype(np.int32),
        "user_ids": None if user_ids is None else list(user_ids),
        "topk": int(topk),
    }
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)
    print("saved to", out.resolve())
