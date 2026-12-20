"""KGAT-style knowledge-aware recommender (Wang et al., KDD 2019), compact version.

Three ingredients, all in this file:

1. Collaborative Knowledge Graph (CKGData)
   users + items + KG entities in ONE graph. Node ids:
       entities : 0 .. n_entities-1      (items are 0 .. n_items-1)
       users    : n_entities + user_id
   Relations: R original KG relations, R inverse ones, 1 "interact", 1 "interact^-1".

2. Knowledge-aware attention + embedding propagation (KGAT.update_attention / propagate)
       pi(h, r, t) = (W_r e_t)^T tanh(W_r e_h + e_r)        softmax over neighbours of h
       e_N(h)      = sum_t pi(h, r, t) e_t
       e_h^(l+1)   = LeakyReLU(W1 (e_h + e_N)) + LeakyReLU(W2 (e_h * e_N))   (bi-interaction)
   Final representation = concat of all layers, score = dot(user, item).

3. Relation-aware regularisation (KGAT.kg_loss)
   TransR margin-free loss:  ||W_r e_h + e_r - W_r e_t||^2 should be smaller for a true tail
   than for a corrupted tail. This is what injects KG structure into the base embeddings.

Training alternates: CF phase (BPR) -> KG phase (TransR) -> refresh attention, like the paper.
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- data
class CKGData:
    """Collaborative knowledge graph built from the train matrix and the KG triples."""

    def __init__(self, train, kg_triples, n_entities, n_relations, seed=0):
        train = train.tocoo()
        self.n_users, self.n_items = train.shape
        self.n_entities = int(n_entities)
        self.n_relations = int(n_relations)  # original KG relations (R)
        self.n_nodes = self.n_entities + self.n_users
        self.rng = np.random.default_rng(seed)

        R = self.n_relations
        self.rel_interact = 2 * R
        self.rel_interact_inv = 2 * R + 1
        self.n_relations_total = 2 * R + 2

        # training pairs for BPR
        self.train_u = train.row.astype(np.int64)
        self.train_i = train.col.astype(np.int64)
        self.pos_keys = np.sort(self.train_u * self.n_items + self.train_i)

        # forward KG triples (used by the TransR loss)
        self.kg = np.asarray(kg_triples, dtype=np.int64)

        # ---- all CKG edges (h, r, t), forward + inverse
        h, r, t = self.kg[:, 0], self.kg[:, 1], self.kg[:, 2]
        uh = self.n_entities + self.train_u
        it = self.train_i
        heads = np.concatenate([h, t, uh, it])
        rels = np.concatenate(
            [
                r,
                r + R,
                np.full_like(uh, self.rel_interact),
                np.full_like(it, self.rel_interact_inv),
            ]
        )
        tails = np.concatenate([t, h, it, uh])

        order = np.argsort(
            rels, kind="stable"
        )  # group by relation for per-relation attention
        self.edge_h, self.edge_r, self.edge_t = heads[order], rels[order], tails[order]
        self.n_edges = len(self.edge_h)

        bounds = np.searchsorted(self.edge_r, np.arange(self.n_relations_total + 1))
        self.rel_slices = [
            (k, int(bounds[k]), int(bounds[k + 1]))
            for k in range(self.n_relations_total)
            if bounds[k + 1] > bounds[k]
        ]

    @classmethod
    def from_arrays(
        cls,
        train,
        item_entity_pairs=None,
        kg_triples=None,
        n_entities=None,
        n_relations=None,
        seed=0,
    ):
        # item_entity_pairs is accepted for API compatibility; the triples already contain those links
        kg_triples = np.asarray(kg_triples, dtype=np.int64)
        if n_entities is None:
            n_entities = max(int(kg_triples[:, [0, 2]].max()) + 1, train.shape[1])
        if n_relations is None:
            n_relations = int(kg_triples[:, 1].max()) + 1
        return cls(train, kg_triples, n_entities, n_relations, seed)

    def stats(self):
        return {
            "users": self.n_users,
            "items": self.n_items,
            "entities": self.n_entities,
            "relations(+inv+interact)": self.n_relations_total,
            "kg_triples": len(self.kg),
            "train_pairs": len(self.train_u),
            "ckg_edges": self.n_edges,
        }

    # ---- samplers
    def sample_cf(self, idx):
        u, i = self.train_u[idx], self.train_i[idx]
        j = self.rng.integers(0, self.n_items, len(u))
        for _ in range(10):  # resample negatives that are positives
            keys = u * self.n_items + j
            pos = np.searchsorted(self.pos_keys, keys)
            bad = (pos < len(self.pos_keys)) & (
                self.pos_keys[np.minimum(pos, len(self.pos_keys) - 1)] == keys
            )
            if not bad.any():
                break
            j[bad] = self.rng.integers(0, self.n_items, bad.sum())
        return u, i, j

    def sample_kg(self, idx):
        h, r, t = self.kg[idx, 0], self.kg[idx, 1], self.kg[idx, 2]
        neg_t = self.rng.integers(0, self.n_entities, len(idx))
        return h, r, t, neg_t


# --------------------------------------------------------------------------- model
class KGAT(nn.Module):
    def __init__(self, data, args):
        super().__init__()
        torch.manual_seed(getattr(args, "seed", 0))  # reproducible initialisation
        self.data = data
        self.n_nodes = data.n_nodes
        self.n_entities = data.n_entities
        self.n_items = data.n_items
        self.kg_l2 = args.kg_l2
        self.cf_l2 = args.cf_l2
        self.rel_slices = data.rel_slices

        d, dr = args.embed_dim, args.rel_dim
        nr = data.n_relations_total
        self.node_emb = nn.Embedding(self.n_nodes, d)
        self.rel_emb = nn.Embedding(nr, dr)
        self.W_r = nn.Parameter(torch.empty(nr, dr, d))
        nn.init.xavier_uniform_(self.node_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        nn.init.xavier_uniform_(self.W_r)

        dims = [d] + list(args.layer_dims)
        self.W1 = nn.ModuleList(
            [nn.Linear(dims[k], dims[k + 1]) for k in range(len(dims) - 1)]
        )
        self.W2 = nn.ModuleList(
            [nn.Linear(dims[k], dims[k + 1]) for k in range(len(dims) - 1)]
        )
        self.drop = nn.Dropout(args.mess_dropout)
        self.out_dim = sum(dims)

        self.register_buffer("edge_h", torch.as_tensor(data.edge_h), persistent=False)
        self.register_buffer("edge_t", torch.as_tensor(data.edge_t), persistent=False)
        self.adj = None
        self._cache = None
        self.to(args.device)
        self.update_attention()

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    # ---- knowledge-aware attention (refreshed once per epoch, no gradient)
    @torch.no_grad()
    def update_attention(self):
        E = self.node_emb.weight
        pi = torch.empty(len(self.edge_h), device=E.device)
        for r, s, e in self.rel_slices:
            W = self.W_r[r]  # (dr, d)
            h = E[self.edge_h[s:e]] @ W.T
            t = E[self.edge_t[s:e]] @ W.T
            pi[s:e] = (t * torch.tanh(h + self.rel_emb.weight[r])).sum(1)
        # softmax over the neighbours of each head node
        mx = torch.full((self.n_nodes,), float("-inf"), device=E.device)
        mx = mx.scatter_reduce(0, self.edge_h, pi, reduce="amax", include_self=True)
        ex = torch.exp(pi - mx[self.edge_h])
        den = torch.zeros(self.n_nodes, device=E.device).index_add_(0, self.edge_h, ex)
        att = ex / den[self.edge_h].clamp_min(1e-12)
        self.att = att  # kept for attention analysis
        idx = torch.stack([self.edge_h, self.edge_t])
        self.adj = torch.sparse_coo_tensor(
            idx, att, (self.n_nodes, self.n_nodes)
        ).coalesce()
        self._cache = None

    # ---- embedding propagation (bi-interaction aggregator)
    def propagate(self):
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self._cache is not None
        ):
            return self._cache
        ego = self.node_emb.weight
        outs = [ego]
        for w1, w2 in zip(self.W1, self.W2):
            side = torch.sparse.mm(self.adj, ego)
            ego = F.leaky_relu(w1(ego + side)) + F.leaky_relu(w2(ego * side))
            ego = self.drop(ego)
            outs.append(F.normalize(ego, dim=1))
        out = torch.cat(outs, dim=1)
        if not self.training and not torch.is_grad_enabled():
            self._cache = out
        return out

    # ---- CF loss (BPR on propagated embeddings)
    def cf_loss(self, u, i, j):
        emb = self.propagate()
        ue, ie, je = emb[self.n_entities + u], emb[i], emb[j]
        pos, neg = (ue * ie).sum(1), (ue * je).sum(1)
        bpr = -F.logsigmoid(pos - neg).mean()
        reg = (ue.pow(2).sum() + ie.pow(2).sum() + je.pow(2).sum()) / 2 / len(u)
        return bpr + self.cf_l2 * reg

    # ---- relation-aware regularisation (TransR)
    def kg_loss(self, h, r, pt, nt):
        W = self.W_r[r]  # (B, dr, d)
        er = self.rel_emb(r)

        def proj(x):
            return torch.bmm(W, self.node_emb(x).unsqueeze(2)).squeeze(2)

        hr, tp, tn = proj(h), proj(pt), proj(nt)
        pos = (hr + er - tp).pow(2).sum(1)
        neg = (hr + er - tn).pow(2).sum(1)
        loss = F.softplus(pos - neg).mean()  # = -log sigmoid(neg - pos)
        reg = (
            (hr.pow(2).sum() + er.pow(2).sum() + tp.pow(2).sum() + tn.pow(2).sum())
            / 2
            / len(h)
        )
        return loss + self.kg_l2 * reg


# --------------------------------------------------------------------------- trainer
class KGATTrainer:
    def __init__(
        self,
        model,
        data,
        lr=1e-3,
        cf_batch=1024,
        kg_batch=2048,
        max_epochs=100,
        eval_every=5,
        patience=3,
        seed=2026,
    ):
        self.model, self.data = model, data
        self.cf_batch, self.kg_batch = cf_batch, kg_batch
        self.max_epochs, self.eval_every, self.patience = (
            max_epochs,
            eval_every,
            patience,
        )
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.dev = next(model.parameters()).device
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

    def _t(self, *arrs):
        return [torch.as_tensor(a, dtype=torch.long, device=self.dev) for a in arrs]

    def _phase(self, n, bs, sampler, loss_fn):
        perm = self.rng.permutation(n)
        tot, steps = 0.0, max(1, n // bs)
        for s in range(steps):
            batch = sampler(perm[s * bs : (s + 1) * bs])
            loss = loss_fn(*self._t(*batch))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            tot += loss.item()
        return tot / steps

    def fit(self, train, val, score_fn, evaluator):
        m, d = self.model, self.data
        best, best_state, bad = -1.0, None, 0
        for epoch in range(1, self.max_epochs + 1):
            m.train()
            m.update_attention()
            cf = self._phase(len(d.train_u), self.cf_batch, d.sample_cf, m.cf_loss)
            kg = self._phase(len(d.kg), self.kg_batch, d.sample_kg, m.kg_loss)
            m.update_attention()  # attention follows new embeddings
            if epoch % self.eval_every == 0:
                m.eval()
                with torch.no_grad():
                    metric = evaluator(score_fn, train, val, ks=(10,))["ndcg@10"]
                print(
                    f"epoch {epoch:3d}  cf {cf:.4f}  kg {kg:.4f}  val ndcg@10 {metric:.4f}"
                )
                if metric > best:
                    best, bad = metric, 0
                    best_state = copy.deepcopy(m.state_dict())
                else:
                    bad += 1
                    if bad >= self.patience:
                        print("early stop")
                        break
        if best_state is not None:
            m.load_state_dict(best_state)
        m.update_attention()
        m.eval()
        return best
