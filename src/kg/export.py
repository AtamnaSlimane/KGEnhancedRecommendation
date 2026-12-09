"""Align the KG built by build_kg.py with the recommender's item index.

Why this step exists
  build_kg.py numbers entities in its own order. The recommenders (data_pipeline.py)
  number items 0..n_items-1 in the order of `split.item_ids`. KG models need
  entity id == item id for every item, so this module re-indexes the KG:

      entity ids   0 .. n_items-1   -> the items, same ids as in the split
      entity ids   n_items .. N-1   -> genres, persons, countries

* Only movies that are items in the split are kept (movies with no positive rating
  are not recommendable). Attribute entities left with no edge are dropped.
* The KG is built from Wikidata only, never from ratings, so it cannot leak test data.

Usage (from 03_CODE)
  python src/kg/export.py --threshold 4
  -> 05_DATASETS/kg/export_th4/{triples.npy, meta.json, entity_names.tsv}
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class KG:
    triples: np.ndarray  # (n_triples, 3) int64: head (always an item), relation, tail
    n_items: int
    n_entities: int
    relations: dict  # name -> id (forward relations only)
    entity_type: list  # entity_type[e] in {"movie", "genre", "person", "country"}
    entity_name: list  # readable name per entity ("" if unknown)

    @property
    def n_relations(self) -> int:
        return len(self.relations)

    def with_inverse(self) -> np.ndarray:
        """Triples plus the reversed ones (relation r -> r + n_relations): what graph
        models such as KGAT / KGIN / RippleNet usually consume."""
        h, r, t = self.triples.T
        inv = np.stack([t, r + self.n_relations, h], axis=1)
        return np.concatenate([self.triples, inv])


def build_item_kg(split, kg_dir: Path) -> KG:
    """Re-index the KG in `kg_dir` (output of build_kg.py) to match `split`'s items."""
    kg_dir = Path(kg_dir)
    ent2id = json.load(open(kg_dir / "entity2id.json"))
    relations = json.load(open(kg_dir / "relation2id.json"))
    id2key = {v: k for k, v in ent2id.items()}  # "movie|1801" -> old id, reversed
    old_triples = np.loadtxt(kg_dir / "kg_triples.tsv", dtype=np.int64, ndmin=2)

    names = {}
    npath = kg_dir / "entity_names.tsv"
    if npath.exists():
        for line in open(npath, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) == 4:
                names[int(p[0])] = p[3]

    # item index i  <-  original movie_id  <-  old KG entity id of "movie|<movie_id>"
    n_items = split.n_items
    old_of_item = np.empty(n_items, dtype=np.int64)
    missing = []
    for i, mid in enumerate(split.item_ids):
        old = ent2id.get(f"movie|{int(mid)}")
        if old is None:
            missing.append(int(mid))
        else:
            old_of_item[i] = old
    if missing:
        raise ValueError(
            f"{len(missing)} split items are not in the KG (e.g. {missing[:5]}). "
            "Rebuild the KG with the same ratings.dat as the split."
        )
    new_of_old = {int(o): i for i, o in enumerate(old_of_item)}  # items first

    # keep edges whose head is a split item; give each tail a new id after the items
    entity_type = ["movie"] * n_items
    entity_name = [""] * n_items
    rows = []
    for h, r, t in old_triples:
        nh = new_of_old.get(int(h))
        if nh is None:
            continue
        nt = new_of_old.get(int(t))
        if nt is None:  # attribute entity: allocate on first use
            nt = len(entity_type)
            new_of_old[int(t)] = nt
            entity_type.append(id2key[int(t)].split("|", 1)[0])
            key = id2key[int(t)].split("|", 1)[1]
            entity_name.append(names.get(int(t), "") or key)
        rows.append((nh, int(r), nt))
    triples = np.array(sorted(set(rows)), dtype=np.int64)
    return KG(triples, n_items, len(entity_type), relations, entity_type, entity_name)


def save_kg(kg: KG, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "triples.npy", kg.triples)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(
            {
                "n_items": kg.n_items,
                "n_entities": kg.n_entities,
                "n_relations": kg.n_relations,
                "relations": kg.relations,
            },
            f,
            indent=1,
        )
    with open(out_dir / "entity_names.tsv", "w", encoding="utf-8") as f:
        for e, (ty, nm) in enumerate(zip(kg.entity_type, kg.entity_name)):
            f.write(f"{e}\t{ty}\t{nm}\n")


def load_kg(out_dir: Path) -> KG:
    out_dir = Path(out_dir)
    meta = json.load(open(out_dir / "meta.json"))
    ty, nm = [], []
    for line in open(out_dir / "entity_names.tsv", encoding="utf-8"):
        _, a, b = (line.rstrip("\n").split("\t") + [""])[:3]
        ty.append(a)
        nm.append(b)
    return KG(
        np.load(out_dir / "triples.npy"),
        meta["n_items"],
        meta["n_entities"],
        meta["relations"],
        ty,
        nm,
    )


def report(kg: KG, split):
    """Sanity numbers, including the head/tail view by TRAIN popularity."""
    deg = np.bincount(kg.triples[:, 0], minlength=kg.n_items)
    pop = np.bincount(split.train["item"].to_numpy(), minlength=kg.n_items)
    order = np.argsort(-pop, kind="stable")
    cut = int(0.2 * kg.n_items)
    head, tail = order[:cut], order[cut:]
    print(f"items {kg.n_items}  entities {kg.n_entities}  triples {len(kg.triples)}")
    print(f"entity types: {dict(Counter(kg.entity_type))}")
    inv = {v: k for k, v in kg.relations.items()}
    for r, c in sorted(Counter(kg.triples[:, 1].tolist()).items()):
        cov = len(set(kg.triples[kg.triples[:, 1] == r, 0].tolist()))
        print(
            f"  {inv[r]:9s}: {c:6d} triples, {cov}/{kg.n_items} items = {100*cov/kg.n_items:.1f}%"
        )
    print(
        f"item degree: head20% mean {deg[head].mean():.2f}, tail80% mean {deg[tail].mean():.2f}"
    )
    no_extra = int((deg == 0).sum())
    print(f"items with no edge at all: {no_extra}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # .../src
    from data.data_pipeline import build_dataset, find_data_dir  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=4, help="0 = use all ratings")
    ap.add_argument("--kg-dir", default=None, help="default: <05_DATASETS>/kg")
    args = ap.parse_args()
    data_dir = find_data_dir()
    kg_dir = Path(args.kg_dir) if args.kg_dir else data_dir / "kg"
    split, _ = build_dataset(data_dir, args.threshold or None)
    kg = build_item_kg(split, kg_dir)
    report(kg, split)
    out = kg_dir / f"export_th{args.threshold}"
    save_kg(kg, out)
    print(f"saved -> {out}")
