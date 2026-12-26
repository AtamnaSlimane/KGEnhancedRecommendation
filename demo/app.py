"""Streamlit demo: baseline vs. KG model, with KG-path explanations.

Run:  streamlit run app.py        (expects ./demo_data from export_demo.py; override with DEMO_DATA=...)
"""

import math
import os
import pathlib
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="KG recommender demo", layout="wide")
DATA = pathlib.Path(
    os.environ.get("DEMO_DATA", pathlib.Path(__file__).parent / "demo_data")
)
PHRASE = {
    "genre": "Same genre",
    "director": "Same director",
    "actor": "Shares actor",
    "country": "Same country",
}


@st.cache_resource(show_spinner="Loading data...")
def load():
    with open(DATA / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    z = np.load(DATA / "recs.npz")
    top = {m: z[f"top_{i}"] for i, m in enumerate(meta["models"])}
    rank = {m: z[f"rank_{i}"] for i, m in enumerate(meta["models"])}
    n_items = meta["n_items"]
    attrs = [[] for _ in range(n_items)]  # item -> [(relation, entity)]
    deg = Counter()  # entity -> number of items linked to it
    for h, r, t in meta["kg_triples"].tolist():
        if h < n_items:
            attrs[h].append((r, t))
            deg[t] += 1
    return meta, top, rank, attrs, deg


meta, top, rank, attrs, deg = load()
titles, n_items = meta["titles"], meta["n_items"]
rel_id = meta["rel"]
rel_name = {v: k for k, v in rel_id.items()}
n_users = len(meta["test_item"])


def label(e):
    return titles[e] if e < n_items else meta["ent_name"].get(e, f"entity {e}")


def history(u):
    a, b = meta["hist_indptr"][u], meta["hist_indptr"][u + 1]
    return meta["hist_indices"][a:b]


def hist_index(hist, allowed):
    by_ent, prof = {}, {r: Counter() for r in allowed}
    for h in hist:
        for r, e in attrs[h]:
            if r in allowed:
                by_ent.setdefault(e, []).append(int(h))
                prof[r][e] += 1
    return by_ent, prof


def explain(item, by_ent, allowed, max_reasons=3):
    out = []
    for r, e in attrs[item]:
        sup = by_ent.get(e) if r in allowed else None
        if sup:
            idf = math.log(
                n_items / max(deg[e], 1)
            )  # rarer shared entity => stronger reason
            out.append((idf * (1 + math.log(len(sup))), r, e, sup))
    out.sort(key=lambda x: -x[0])
    return out[:max_reasons]


def reason_md(r, e, sup):
    sup = sorted(sup, key=lambda i: -meta["pop"][i])
    shown = ", ".join(f"*{titles[i]}*" for i in sup[:2])
    more = f" (+{len(sup) - 2} more)" if len(sup) > 2 else ""
    return f"{PHRASE.get(rel_name[r], 'Linked via ' + rel_name[r])} **{label(e)}**, also in {shown}{more}"


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Controls")
st.session_state.setdefault("user", 0)
st.sidebar.button(
    "Random user",
    on_click=lambda: st.session_state.update(user=int(np.random.randint(n_users))),
)
user = int(st.sidebar.number_input("User index", 0, n_users - 1, key="user"))
models = meta["models"]
base = st.sidebar.selectbox(
    "Baseline",
    models,
    index=next((models.index(m) for m in ("LightGCN", "BPR-MF") if m in models), 0),
)
kg_default = next((m for m in ("KGAT w/o actor", "KGAT") if m in models), models[-1])
kgm = st.sidebar.selectbox("KG model", models, index=models.index(kg_default))
K = st.sidebar.slider("List length", 5, meta["topk"], 10)
all_rels = sorted(rel_id, key=rel_id.get)
chosen = st.sidebar.multiselect(
    "Relations used in explanations",
    all_rels,
    default=[r for r in all_rels if r != "actor"],
)
allowed = {rel_id[r] for r in chosen}
st.sidebar.caption(
    "Default drops *actor*: the final model was trained without it, so explanations "
    "should not rely on it either."
)


tab_rec, tab_cmp = st.tabs(["Recommendations for a user", "Model comparison"])

# ---------------------------------------------------------------- tab 1: recommendations
with tab_rec:
    # ---------------------------------------------------------------- user header
    hist = history(user)
    by_ent, prof = hist_index(hist, allowed)
    uid = meta["user_ids"][user] if meta["user_ids"] else None
    st.title("Knowledge-graph recommendations: baseline vs. KG model")
    st.markdown(
        f"**User {user}**"
        + (f" (MovieLens id {uid})" if uid is not None else "")
        + f" · {len(hist)} movies liked (rated ≥ 4)"
    )

    with st.expander("Taste profile and watch history", expanded=False):
        cols = st.columns(max(len(allowed), 1))
        for c, r in zip(cols, sorted(allowed)):
            c.markdown(f"**Top {rel_name[r]}**")
            for e, n in prof[r].most_common(4):
                c.write(f"{label(e)} ({n})")
        pop_sorted = sorted(hist.tolist(), key=lambda i: -meta["pop"][i])
        st.markdown(
            "**Some of the movies in the history:** "
            + ", ".join(titles[i] for i in pop_sorted[:25])
        )

    held = int(meta["test_item"][user])
    st.info(
        f"Held-out item (never shown to the models): **{titles[held]}** · "
        f"rank in {base}: {int(rank[base][user]) + 1} · rank in {kgm}: {int(rank[kgm][user]) + 1}"
    )

    # ---------------------------------------------------------------- the two lists
    def render(model, other, col, explain_flag):
        items = top[model][user][:K].tolist()
        expl = {i: explain(i, by_ent, allowed) for i in items}
        n_expl = sum(1 for i in items if expl[i])
        avg_pop = float(np.mean([meta["pop"][i] for i in items]))
        col.subheader(model)
        c1, c2, c3 = col.columns(3)
        c1.metric("With a KG explanation", f"{n_expl}/{K}")
        c2.metric("Avg. popularity", f"{avg_pop:.0f}")
        c3.metric("Held-out in list", "yes" if held in items else "no")
        for pos, i in enumerate(items, 1):
            with col.container(border=True):
                tags = []
                if held == i:
                    tags.append("✅ held-out item")
                if i not in top[other][user][:K]:
                    tags.append("only in this list")
                st.markdown(
                    f"**{pos}. {titles[i]}**"
                    + (f"  ·  _{' · '.join(tags)}_" if tags else "")
                )
                if expl[i]:
                    for _, r, e, sup in expl[i]:
                        st.markdown("- " + reason_md(r, e, sup))
                else:
                    st.caption(
                        "No KG link to the user's history with the selected relations."
                    )

    left, right = st.columns(2)
    render(base, kgm, left, True)
    render(kgm, base, right, True)

    overlap = len(set(top[base][user][:K].tolist()) & set(top[kgm][user][:K].tolist()))
    st.caption(
        f"Overlap between the two lists: {overlap}/{K}.  "
        "Explanations are KG paths between a recommended movie and movies in the user's history "
        "(rarer shared entities rank higher). They are computed from the graph, not read from the model's "
        "attention weights, and are shown for the baseline too so the two lists can be compared fairly."
    )


# ================================================================ tab 2: model comparison
held_items = meta["test_item"].astype(int)
hist_size = np.diff(meta["hist_indptr"])
pop = meta["pop"]
gid = rel_id.get("genre")


@st.cache_resource
def genre_matrix():
    """item x genre multi-hot matrix built from the KG."""
    if gid is None:
        return None, []
    ents = sorted({e for i in range(n_items) for r, e in attrs[i] if r == gid})
    col = {e: j for j, e in enumerate(ents)}
    G = np.zeros((n_items, len(ents)), dtype=np.float32)
    for i in range(n_items):
        for r, e in attrs[i]:
            if r == gid:
                G[i, col[e]] = 1
    return G, ents


@st.cache_data(show_spinner="Computing diversity...")
def beyond_accuracy(model, K):
    t = top[model][:, :K]
    out = {
        "Coverage": len(np.unique(t)) / n_items,
        "Avg. popularity": float(pop[t].mean()),
        "Novelty (bits)": float((-np.log2((pop[t] + 1) / n_users)).mean()),
    }
    G, _ = genre_matrix()
    if G is not None:
        g = G[t]  # users x K x genres
        inter = np.einsum("ukg,ulg->ukl", g, g)
        size = g.sum(2)
        union = size[:, :, None] + size[:, None, :] - inter
        dist = 1 - np.where(union > 0, inter / np.maximum(union, 1), 0)
        off = ~np.eye(K, dtype=bool)
        out["Diversity (genre)"] = float(dist[:, off].mean())
    return out


@st.cache_data(show_spinner="Computing KG connectivity of held-out items...")
def connectivity(allowed_t):
    allowed = set(allowed_t)
    item_ents = [
        frozenset(e for r, e in attrs[i] if r in allowed) for i in range(n_items)
    ]
    out = np.zeros(n_users, dtype=int)
    for u in range(n_users):
        hs = history(u)
        hent = set().union(*[item_ents[h] for h in hs]) if len(hs) else set()
        out[u] = len(item_ents[held_items[u]] & hent)
    return out


def per_user(model, K):
    r = rank[model]
    hit = (r < K).astype(float)
    ndcg = np.where(r < K, 1.0 / np.log2(r + 2), 0.0)
    return hit, ndcg


def ci95(x):
    return 1.96 * x.std(ddof=1) / math.sqrt(len(x))


def boot(d, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return d.mean(), np.percentile(b, [2.5, 97.5])


def group_labels():
    """name -> (label per user, ordered labels). Held-out item and user properties."""
    G, gents = genre_matrix()
    groups = {}
    groups["User activity (movies in history)"] = pd.qcut(
        hist_size, 4, duplicates="drop"
    ).astype(str)
    groups["Held-out item popularity (train count)"] = pd.cut(
        pop[held_items],
        [-1, 4, 49, 499, np.inf],
        labels=["<5 (long tail)", "5-49", "50-499", "500+"],
    ).astype(str)
    conn = connectivity(tuple(sorted(allowed)))
    groups["KG connection of held-out item to history"] = pd.cut(
        conn, [-1, 0, 2, 5, np.inf], labels=["0 shared entities", "1-2", "3-5", "6+"]
    ).astype(str)
    return groups, conn


def group_table(models, K, labels):
    df = pd.DataFrame({"g": labels})
    for m in models:
        df[m] = per_user(m, K)[0]
    t = df.groupby("g").agg(
        **{"users": ("g", "size")}, **{m: (m, "mean") for m in models}
    )
    return t


with tab_cmp:
    st.header("Which model is better, by how much, where and why")
    c1, c2 = st.columns([3, 1])
    cmp_models = c1.multiselect(
        "Models to compare", models, default=[m for m in models if m != "ItemPop"]
    )
    K2 = c2.selectbox("K", [10, 20], index=0)
    if len(cmp_models) < 2:
        st.warning("Select at least two models.")
        st.stop()

    # ---- 1. overall ------------------------------------------------------------
    st.subheader("1. Overall: which model is better?")
    rows = {}
    for m in cmp_models:
        hit, nd = per_user(m, K2)
        rr = 1.0 / (rank[m] + 1)
        row = {
            f"Recall@{K2}": hit.mean(),
            "± 95% CI": ci95(hit),
            f"nDCG@{K2}": nd.mean(),
            "MRR": rr.mean(),
            "Median rank of held-out": float(np.median(rank[m]) + 1),
        }
        row.update(beyond_accuracy(m, K2))
        rows[m] = row
    T = pd.DataFrame(rows).T
    acc_cols = [f"Recall@{K2}", f"nDCG@{K2}", "MRR"]
    plus_cols = acc_cols + [
        c for c in ("Coverage", "Novelty (bits)", "Diversity (genre)") if c in T.columns
    ]
    try:
        st.dataframe(
            T.style.highlight_max(subset=plus_cols, color="#2e7d3240")
            .highlight_min(subset=["Median rank of held-out"], color="#2e7d3240")
            .format(
                "{:.4f}",
                subset=[
                    c
                    for c in T.columns
                    if c
                    not in (
                        "Avg. popularity",
                        "Median rank of held-out",
                        "Novelty (bits)",
                    )
                ],
            )
            .format(
                "{:.1f}",
                subset=["Avg. popularity", "Median rank of held-out", "Novelty (bits)"],
            ),
        )
    except Exception:
        st.dataframe(T.round(4))
    best = T[f"Recall@{K2}"].idxmax()
    st.caption(
        f"Green = best in column. Best Recall@{K2}: **{best}** ({T.loc[best, f'Recall@{K2}']:.4f}). "
        f"Differences smaller than the ± CI are within noise (one held-out item per user; {n_users} users). "
        "Coverage, novelty and diversity measure what the lists look like, not whether they are right."
    )

    # ---- 2. head to head --------------------------------------------------------
    st.subheader("2. Head to head: is the gain real?")
    a_col, b_col = st.columns(2)
    A = a_col.selectbox("Model A", cmp_models, index=len(cmp_models) - 1, key="A")
    B = b_col.selectbox("Model B", cmp_models, index=0, key="B")
    if A != B:
        hA, nA = per_user(A, K2)
        hB, nB = per_user(B, K2)
        both = int(((hA == 1) & (hB == 1)).sum())
        onlyA = int(((hA == 1) & (hB == 0)).sum())
        onlyB = int(((hA == 0) & (hB == 1)).sum())
        none = int(((hA == 0) & (hB == 0)).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Only {A} hits", onlyA)
        m2.metric(f"Only {B} hits", onlyB)
        m3.metric("Both hit", both)
        m4.metric("Neither", none)
        for name, d in ((f"Recall@{K2}", hA - hB), (f"nDCG@{K2}", nA - nB)):
            mean, ci = boot(d)
            sig = ci[0] > 0 or ci[1] < 0
            st.write(
                f"**{A} − {B}, {name}:** {mean:+.4f}  (95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]) → "
                + ("**significant**" if sig else "not significant (the CI includes 0)")
            )
        st.caption(
            "Paired bootstrap over users. Models are compared on the same users and the same held-out items."
        )
    else:
        st.info("Choose two different models.")

    # ---- 3. where ---------------------------------------------------------------
    st.subheader("3. Where does each model win?")
    groups, conn = group_labels()
    G, gents = genre_matrix()
    group_choice = st.selectbox(
        "Break results down by",
        list(groups) + (["Genre of held-out item"] if G is not None else []),
    )
    if group_choice == "Genre of held-out item":
        counts = G[held_items].sum(0)
        keep = np.argsort(-counts)[:10]
        recs = []
        for j in keep:
            mask = G[held_items][:, j] > 0
            r = {"group": label(gents[j]), "users": int(mask.sum())}
            for m in cmp_models:
                r[m] = per_user(m, K2)[0][mask].mean()
            recs.append(r)
        GT = pd.DataFrame(recs).set_index("group")
    else:
        GT = group_table(cmp_models, K2, groups[group_choice])
        if group_choice.startswith("Held-out item pop"):
            GT = GT.reindex(
                [
                    i
                    for i in ["<5 (long tail)", "5-49", "50-499", "500+"]
                    if i in GT.index
                ]
            )
        if group_choice.startswith("KG connection"):
            GT = GT.reindex(
                [i for i in ["0 shared entities", "1-2", "3-5", "6+"] if i in GT.index]
            )
    st.bar_chart(GT[cmp_models], y_label=f"Recall@{K2}")
    GT_show = GT.copy()
    GT_show["small group"] = np.where(GT_show["users"] < 100, "n < 100: unreliable", "")
    st.dataframe(GT_show.round(4))

    if A != B:
        big = GT[GT["users"] >= 100]
        if len(big):
            diff = big[A] - big[B]
            st.markdown(
                f"**{A} vs {B} in this breakdown (groups with ≥ 100 users):** "
                f"largest advantage for {A} in *{diff.idxmax()}* ({diff.max():+.4f}); "
                f"largest advantage for {B} in *{diff.idxmin()}* ({-diff.min():+.4f})."
            )

    # ---- 4. why -----------------------------------------------------------------
    st.subheader(
        "4. Why: does the KG help when the held-out item is connected to the history?"
    )
    cg = group_table(
        cmp_models, K2, groups["KG connection of held-out item to history"]
    )
    cg = cg.reindex(
        [i for i in ["0 shared entities", "1-2", "3-5", "6+"] if i in cg.index]
    )
    st.dataframe(cg.round(4))
    share0 = float((conn == 0).mean())
    st.caption(
        "For each user: how many KG entities (with the relations selected in the sidebar) the held-out movie shares "
        "with the movies the user already liked. A KG model has something to exploit only when this is > 0. "
        f"Here, {share0:.0%} of held-out movies share nothing with the user's history, so the KG cannot help those users."
    )
    if A != B and {"0 shared entities", "6+"} <= set(cg.index):
        st.write(
            f"{A} − {B} Recall@{K2}: "
            f"**{cg.loc['0 shared entities', A] - cg.loc['0 shared entities', B]:+.4f}** with no KG connection, "
            f"**{cg.loc['6+', A] - cg.loc['6+', B]:+.4f}** with 6+ shared entities. "
            "If the KG model helps because of the KG, the gap should grow with the connection."
        )

    # ---- 5. how: hit curve --------------------------------------------------------
    st.subheader("5. How: how far down the list is the held-out movie?")
    ks = np.array([1, 2, 5, 10, 20, 50, 100, 200])
    curve = pd.DataFrame(
        {m: [(rank[m] < k).mean() for k in ks] for m in cmp_models}, index=ks
    )
    curve.index.name = "K"
    st.line_chart(
        curve, y_label="Recall@K (share of users whose held-out item is in the top-K)"
    )
