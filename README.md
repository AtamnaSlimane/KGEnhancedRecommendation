# KG-Enhanced Recommendation on MovieLens-1M

Does a knowledge graph make movie recommendations better? This project builds a knowledge graph for MovieLens-1M from Wikidata and compares KG-aware recommenders (KG-BPR-MF, KGAT) with collaborative-filtering baselines under one evaluation protocol. It includes a Streamlit demo that explains recommendations with KG paths.

**Author:** Atamna Slimane

## Results

Test set, full ranking over 3,533 movies, 6,035 users, seed 0.

| Model | Recall@10 | nDCG@10 | Recall@20 | nDCG@20 | Coverage@10 |
|---|---|---|---|---|---|
| ItemPop | 0.0391 | 0.0192 | 0.0676 | 0.0264 | 0.033 |
| ItemKNN (k=20) | 0.0709 | 0.0351 | 0.1226 | 0.0480 | 0.340 |
| BPR-MF | 0.0739 | 0.0364 | 0.1213 | 0.0483 | 0.432 |
| **LightGCN** | **0.0795** | **0.0381** | **0.1349** | **0.0520** | 0.414 |
| KG-BPR-MF | 0.0719 | 0.0341 | 0.1191 | 0.0459 | **0.445** |
| KGAT | 0.0752 | 0.0376 | 0.1287 | 0.0509 | 0.410 |

**Takeaways**

- LightGCN is the most accurate model. Adding the knowledge graph did not beat a strong collaborative-filtering baseline here.
- KGAT is slightly ahead of BPR-MF, but the difference is not significant (paired bootstrap, 95% CI).
- The gap between LightGCN and KGAT has not been tested for significance.

Over 3 seeds (LightGCN was not included):

| Model | Recall@10 | nDCG@10 |
|---|---|---|
| BPR-MF | 0.0720 ± 0.0016 | 0.0350 ± 0.0010 |
| KG-BPR-MF | 0.0713 ± 0.0029 | 0.0352 ± 0.0022 |
| KGAT | 0.0756 ± 0.0008 | 0.0371 ± 0.0007 |

### Limitations

- **Cold items:** with 10% of items hidden from training, the KGAT variants tested reached 0 recall@10, below random (0.0028). The graph did not solve cold start in this setup.
- **Long tail:** no model retrieved any held-out movie with fewer than 5 training interactions (36 users). This was measured for BPR-MF, KG-BPR-MF and KGAT.
- **Split ties:** many ML-1M ratings share a timestamp; ties are broken by movie ID.

## Evaluation protocol

- **Feedback:** a rating of 4 or more is a positive interaction.
- **Split:** per user, the last positive is test, the second-last is validation and the rest is training.
- **Ranking:** every user is ranked against all items, with no sampled negatives. Seen items are masked.
- **Tuning:** hyper-parameters are chosen on validation.

| Users | Items | Train interactions | Density | Cold test items |
|---|---|---|---|---|
| 6,035 | 3,533 | 563,206 | 2.64% | 4 |

## Knowledge graph

Movies are linked to Wikidata by title and year. The graph is built from Wikidata only, never from ratings, so it cannot leak test data.

11,921 entities and 40,420 triples; all 3,533 items have at least one link.

| Relation | Triples |
|---|---|
| actor | 26,336 |
| genre | 5,970 |
| country | 4,391 |
| director | 3,723 |

## Quick start: the demo

The demo uses precomputed recommendations, so it needs no dataset, GPU or PyTorch.

```bash
git clone https://github.com/AtamnaSlimane/KGEnhancedRecommendation.git
cd KGEnhancedRecommendation
pip install streamlit numpy pandas jinja2
streamlit run demo/app.py
```

It shows a baseline and a KG model side by side for any user, explains each movie through shared genres, directors, actors or countries, and compares models across user and item groups.

The explanations are read from the graph. They are not the model's attention weights.

## Reproducing the experiments

### 1. Data layout

Download [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/). The code expects a `05_DATASETS` folder **next to** the repository folder (see `src/config.py`):

```
project/
├── 05_DATASETS/
│   ├── ratings.dat
│   ├── movies.dat
│   ├── users.dat
│   └── kg/                  # created in step 3
└── KGEnhancedRecommendation/
```

### 2. Install

Developed with Python 3.14. From the repository folder:

```bash
python -m venv .venv
source .venv/bin/activate
grep -v '^-e ' requirements.txt > /tmp/requirements.txt
pip install -r /tmp/requirements.txt
pip install -e .
```

`requirements.txt` pins Linux CUDA packages. On other systems, install PyTorch for your platform, then the remaining libraries.

### 3. Build the knowledge graph

This queries Wikidata, so it needs a network connection and may be rate limited. Set your own contact in `UA` in `src/kg/build_kg.py` first.

```bash
python -m src.kg.build_kg link   --out kg
python -m src.kg.build_kg sample --out kg   # fill the `correct` column in link_sample.csv
python -m src.kg.build_kg score  --out kg   # linking precision
python -m src.kg.build_kg build  --out kg
python src/kg/export.py --threshold 4       # writes kg/export_th4/
```

`sample` and `score` are only needed to check linking quality. Since Wikidata changes over time, a rebuilt graph may differ slightly.

### 4. Run the notebooks in order

| Notebook | Purpose |
|---|---|
| `01_exploration` | Dataset analysis |
| `02_data_pipeline_validation` | Split and leakage checks |
| `03_evaluation_baselines` | ItemPop, ItemKNN, BPR-MF, LightGCN |
| `04_kg_models` | KG-BPR-MF, KGAT, ablations, seeds, cold items |
| `05_comparison` | Tables, significance tests, plots |
| `06_app_export` | Exports the demo data |

Results are written to `notebooks/results/`, which is not tracked by git. Allow about 1 GB for the score matrices.

## Project structure

```
src/
├── config.py          paths
├── data/              loading, implicit feedback, leave-one-out split
├── evaluation/        full-ranking recall, nDCG, coverage, popularity
├── kg/                Wikidata linking, graph construction, export
└── models/            popularity, ItemKNN, BPR-MF, LightGCN, KG-BPR-MF, KGAT
notebooks/             experiments, in run order
demo/                  Streamlit app and exported data
```

## References

- Rendle et al., *BPR: Bayesian Personalized Ranking from Implicit Feedback*, UAI 2009
- He et al., *LightGCN*, SIGIR 2020
- Wang et al., *KGAT: Knowledge Graph Attention Network for Recommendation*, KDD 2019
- Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015
