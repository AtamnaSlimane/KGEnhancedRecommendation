import copy

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


class KGBPRMF:
    """
    KG-augmented BPR-MF.

    Item representation:
        q_i = item_id_embedding + mean(KG neighbor embeddings)

    Joint objective:
        L = BPR + kg_weight * TransE + reg * L2

    KG triples:
        (head, relation, tail)

    item_entity_pairs:
        (movie_item_id, KG_entity_id)
    """

    def __init__(
        self,
        dim=64,
        lr=1e-3,
        reg=1e-4,
        kg_weight=0.01,
        margin=1.0,
        batch_size=4096,
        max_epochs=100,
        eval_every=5,
        patience=3,
        seed=0,
        device=None,
        verbose=True,
    ):
        self.dim = dim
        self.lr = lr
        self.reg = reg
        self.kg_weight = kg_weight
        self.margin = margin
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.eval_every = eval_every
        self.patience = patience
        self.seed = seed
        self.verbose = verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _sample_negatives(self, users, rng):
        neg = rng.integers(0, self.n_items_, len(users))

        for _ in range(10):
            keys = users.astype(np.int64) * self.n_items_ + neg
            idx = np.minimum(
                np.searchsorted(self.pos_keys_, keys),
                len(self.pos_keys_) - 1,
            )
            bad = self.pos_keys_[idx] == keys

            if not bad.any():
                break

            neg[bad] = rng.integers(0, self.n_items_, bad.sum())

        return neg

    def _item_embeddings(self):
        """ID embedding + mean KG-neighbor embedding."""

        item_ids = self.item_entity_pairs_[:, 0]
        entity_ids = self.item_entity_pairs_[:, 1]

        item_t = torch.as_tensor(item_ids, device=self.device)
        entity_t = torch.as_tensor(entity_ids, device=self.device)

        entity_vectors = self.entity_emb(entity_t)

        aggregated = torch.zeros(
            self.n_items_,
            self.dim,
            device=self.device,
        )

        aggregated.index_add_(0, item_t, entity_vectors)

        counts = torch.zeros(self.n_items_, 1, device=self.device)

        counts.index_add_(
            0,
            item_t,
            torch.ones(len(item_t), 1, device=self.device),
        )

        aggregated = aggregated / counts.clamp(min=1)

        return self.item_emb.weight + aggregated

    def _transe_loss(self, triple_indices, rng):
        """TransE margin-ranking loss with corrupted tails."""

        triples = self.kg_triples_[triple_indices]

        h = torch.as_tensor(triples[:, 0], device=self.device)
        r = torch.as_tensor(triples[:, 1], device=self.device)
        t = torch.as_tensor(triples[:, 2], device=self.device)

        neg_t = rng.integers(0, self.n_entities_, len(triples))

        # Avoid corrupting a triple with its original tail.
        same = neg_t == triples[:, 2]
        neg_t[same] = (neg_t[same] + 1) % self.n_entities_

        neg_t = torch.as_tensor(neg_t, device=self.device)

        h_emb = self.entity_emb(h)
        r_emb = self.relation_emb(r)
        t_emb = self.entity_emb(t)
        nt_emb = self.entity_emb(neg_t)

        pos_dist = torch.norm(h_emb + r_emb - t_emb, p=1, dim=1)

        neg_dist = torch.norm(h_emb + r_emb - nt_emb, p=1, dim=1)

        return F.relu(self.margin + pos_dist - neg_dist).mean()

    def fit(
        self,
        train,
        item_entity_pairs,
        kg_triples,
        n_entities,
        n_relations,
        val_metric=None,
    ):
        coo = sp.coo_matrix(train)

        n_users, self.n_items_ = coo.shape

        tr_u = coo.row.astype(np.int64)
        tr_i = coo.col.astype(np.int64)

        self.pos_keys_ = np.sort(tr_u * self.n_items_ + tr_i)

        self.item_entity_pairs_ = np.asarray(item_entity_pairs, dtype=np.int64).reshape(
            -1, 2
        )

        self.kg_triples_ = np.asarray(kg_triples, dtype=np.int64).reshape(-1, 3)

        self.n_entities_ = int(n_entities)
        self.n_relations_ = int(n_relations)

        if len(self.item_entity_pairs_) == 0:
            raise ValueError("No item-entity links provided.")

        if len(self.kg_triples_) == 0:
            raise ValueError("No KG triples provided.")

        if (
            self.item_entity_pairs_[:, 0].min() < 0
            or self.item_entity_pairs_[:, 0].max() >= self.n_items_
        ):
            raise ValueError("Invalid MovieLens item IDs.")

        if (
            self.item_entity_pairs_[:, 1].min() < 0
            or self.item_entity_pairs_[:, 1].max() >= self.n_entities_
        ):
            raise ValueError("Invalid entity IDs.")

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self.user_emb = nn.Embedding(n_users, self.dim).to(self.device)

        self.item_emb = nn.Embedding(self.n_items_, self.dim).to(self.device)

        self.entity_emb = nn.Embedding(self.n_entities_, self.dim).to(self.device)

        self.relation_emb = nn.Embedding(self.n_relations_, self.dim).to(self.device)

        for emb in (
            self.user_emb,
            self.item_emb,
            self.entity_emb,
            self.relation_emb,
        ):
            nn.init.normal_(emb.weight, std=0.1)

        opt = torch.optim.Adam(
            [
                *self.user_emb.parameters(),
                *self.item_emb.parameters(),
                *self.entity_emb.parameters(),
                *self.relation_emb.parameters(),
            ],
            lr=self.lr,
        )

        self.history_ = []

        best = -np.inf
        best_state = None
        bad_evals = 0

        for epoch in range(1, self.max_epochs + 1):
            perm = rng.permutation(len(tr_u))
            kg_perm = rng.permutation(len(self.kg_triples_))

            total = 0.0
            n_batches = 0

            for s in range(0, len(perm), self.batch_size):
                b = perm[s : s + self.batch_size]

                u = tr_u[b]
                i = tr_i[b]
                j = self._sample_negatives(u, rng)

                u_t, i_t, j_t = (
                    torch.as_tensor(x, device=self.device) for x in (u, i, j)
                )

                U = self.user_emb(u_t)
                I = self._item_embeddings()

                pos = (U * I[i_t]).sum(dim=1)
                neg = (U * I[j_t]).sum(dim=1)

                bpr_loss = -F.logsigmoid(pos - neg).mean()

                kg_idx = kg_perm[
                    n_batches * self.batch_size : (n_batches + 1) * self.batch_size
                ]

                if len(kg_idx) == 0:
                    kg_idx = rng.integers(
                        0,
                        len(self.kg_triples_),
                        size=len(b),
                    )

                kg_loss = self._transe_loss(kg_idx, rng)

                # Regularization on the BPR batch embeddings.
                reg_loss = (
                    U.pow(2).sum() + I[i_t].pow(2).sum() + I[j_t].pow(2).sum()
                ) / len(b)

                loss = bpr_loss + self.kg_weight * kg_loss + self.reg * reg_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

                total += loss.item()
                n_batches += 1

            metric = None

            if val_metric is not None and epoch % self.eval_every == 0:
                metric = val_metric(self.score)

                if metric > best:
                    best = metric
                    bad_evals = 0
                    best_state = copy.deepcopy(self.state_dict())
                else:
                    bad_evals += 1

                if self.verbose:
                    print(
                        f"epoch {epoch:3d} "
                        f"loss {total / n_batches:.4f} "
                        f"val {metric:.4f}"
                    )

            self.history_.append((epoch, total / n_batches, metric))

            if metric is not None and bad_evals >= self.patience:
                if self.verbose:
                    print("early stop")
                break

        if best_state is not None:
            self.load_state_dict(best_state)

        return self

    def state_dict(self):
        return {
            "user": self.user_emb.state_dict(),
            "item": self.item_emb.state_dict(),
            "entity": self.entity_emb.state_dict(),
            "relation": self.relation_emb.state_dict(),
        }

    def load_state_dict(self, state):
        self.user_emb.load_state_dict(state["user"])
        self.item_emb.load_state_dict(state["item"])
        self.entity_emb.load_state_dict(state["entity"])
        self.relation_emb.load_state_dict(state["relation"])

    def score(self, users):
        with torch.no_grad():
            users = torch.as_tensor(
                np.asarray(users),
                dtype=torch.long,
                device=self.device,
            )

            U = self.user_emb(users)
            I = self._item_embeddings()

            return (U @ I.T).cpu().numpy()
