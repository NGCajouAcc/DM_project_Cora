PageRank, Personalized PageRank, RWR iteration

## Author / TEAM 14
202322232 남기찬

박승현

## Overview

Given a paper and the references it already cites, which other papers in the corpus should it cite?
We study this personalised paper recommendation problem on the Cora citation graph with three
link-analysis algorithms from the Link Analysis, DM_11 course.

| # | Algorithm | Lecture slides | Role in the pipeline |
|---|-----------|----------------|----------------------|
| 1 | **PageRank (PR)** | DM_11 7–41p | Global importance of every paper; non-personalised reference ranking |
| 2 | **Personalized PageRank (PPR)** (= Topic-Specific PageRank) | DM_11 43–47p | Ranks papers close to an interest profile = a set of seed papers (the query's known references in Exp 1; k papers of one topic in Exp 2) |
| 3 | **Random Walk with Restart (RWR)** | DM_11 49–56p | Ranks papers close to a single query paper (teleport set = {q}) |

All three share one power-iteration routine (`src/coralink/ranking.py`) and differ only in the teleport vector. 
We therefore also report where they are equivalent. RWR from q is provably proportional to PPR whose teleport set is q's out-neighbourhood (tested in `tests/test_ranking.py`), so on the directed citation graph PPR(known refs) and RWR(q) produce identical rankings, while on the undirected view they differ for papers that are cited by others.

Two experiments:
* **Exp 1 – citation recommendation.** Hide one reference of each query paper, rank all candidates,
  measure Recall@K / NDCG@K / MRR / Coverage@10 (200 validation + 400 test queries × 5 random splits).
* **Exp 2 – Topic-Specific Ranking.** Express an interest in a topic by k seed papers (k = 1 is RWR,
  k ≥ 2 is PPR) and measure topic precision of the ranking on papers whose labels are held out.

![pipeline](figures/fig_pipeline.png)


## Repository layout
```
data/raw/                      # Cora files (downloaded, not committed)
scripts/download_data.py       # data acquisition + SHA-256 check
src/coralink/data.py           # loading Cora, adjacency matrices
src/coralink/ranking.py        # PR / PPR / RWR power iteration (team-written)
src/coralink/evaluation.py     # splits, baselines, metrics (team-written)
experiments/exp1_citation_recommendation.py
experiments/exp2_topic_ranking.py
experiments/make_tables_figures.py   # every results table and figure (report + extras)
experiments/make_pipeline_figure.py
tests/test_ranking.py          # correctness checks
results/                       # raw experiment outputs (CSV) + results/tables/*.md|csv
figures/                       # PNG figures (report figures 1–3 and extra plots)
run_all.sh                     # reproduces everything
```

## Environment / setup
```bash
pip install -r requirements.txt
```
numpy>=1.26

scipy>=1.11

pandas>=2.2

networkx>=3.2

matplotlib>=3.8

tabulate>=0.9

pytest>=7.0 

## Run Commands (Reproducing tables/figures)
```bash
#if have linux, with requirements
bash run_all.sh
#if have windows, with requirements
bash run_all.bat
#OR... step by step
python scripts/download_data.py
python -m pytest -q tests                           # (or python tests/test_ranking.py), not essential, for sanity test
python experiments/exp1_citation_recommendation.py
python experiments/exp2_topic_ranking.py
python experiments/make_tables_figures.py            # results/tables/, figures/
python experiments/make_pipeline_figure.py
```
All random seeds are fixed in the scripts; command-line options (`--repeats`, `--n-val`, `--n-test`,`--draws`) default to the reported configuration and are saved to `results/exp*_config.json`.

## Data source and acquisition
* **Dataset:** Cora (LINQS release) (https://linqs.org/datasets/) (Original source: McCallum et al.; LINQS release described in Sen et al.)
* **Official URL:** <https://linqs-data.soe.ucsc.edu/public/datasets/cora/cora.zip> (`python scripts/download_data.py` downloads from LINQS and falls back to a verbatim mirror of the same two files (<https://github.com/tkipf/pygcn/tree/master/data/cora>))
* **How we obtained it:** `python scripts/download_data.py` downloads from LINQS and falls back to a verbatim mirror of the same two files (<https://github.com/tkipf/pygcn/tree/master/data/cora>) when LINQS is unreachable. The files used for the reported results have SHA-256
  `b8ebed0f…46e9c8ee` (`cora.content`) and `ec1a3723…42d5945e` (`cora.cites`); the script prints whether your download matches. Accessed 2026-11-28.
* **Format:** `cora.content` = `<paper_id> <1433 binary word attributes> <class>`;
  `cora.cites` = `<cited paper id> <citing paper id>` (edge direction citing → cited).
* **Licence:** no redistribution licence is stated by the provider, so the raw files are not committed (see `.gitignore`); the script downloads them.

## Preprocessing
1. Map paper ids to indices 0…2707; build the directed adjacency matrix (citing → cited).
2. Build an undirected (symmetrised, binary) view as an alternative graph.
3. Column-stochastic transition matrix `M[j, i] = 1/outdeg(i)`; dead ends (486 papers that cite
   nothing inside the corpus) keep an all-zero column — their mass is re-inserted through the
   teleport vector (DM_11 p. 40).
4. TF-IDF weighting of the word vectors — used only by the Text (TF-IDF) baseline.

## Algorithms (implemented by the author, `src/coralink/ranking.py`)
`r ← βMr;  r ← r + (1 − Σr)·v` iterated until the L1 change < 1e-12, started from `v`.
* PR: `v` uniform over all papers. PPR: `v` uniform over the set S of seed papers. RWR: `v` = one-hot on q.
* Validated against two worked examples in DM_11 (33 and 46p) and against `networkx.pagerank`
  (max difference < 1e-9) — `python tests/test_ranking.py`.
* β (follow-link probability) grid {0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95}; chosen on validation data only.
* Changing β or the graph view is a sensitivity study, not an additional algorithm.

## Experiments and evaluation
| | Exp 1 – citation recommendation | Exp 2 – Topic-Specific Ranking |
|---|---|---|
| Queries | papers citing ≥ 2 corpus papers; one random reference hidden (edge removed from the graph) | 7 topics × k ∈ {1,2,5,10,20} seed papers × 10 draws |
| Split | 200 validation / 400 test queries, disjoint, per repeat | stratified label pools: seed paper 40% / validation 20% / test 40% |
| Candidates | all papers except q and its known references | papers in the validation or test pool |
| Metrics | Recall@{5,10,20}, NDCG@{5,10,20}, MRR, Coverage@10 | P@{10,50,100}, NDCG@{10,50,100}, AP |
| Model selection | β per method & graph view by validation NDCG@10 | β per method & graph view by validation P@50 |
| Baselines | Random, Popularity (in-degree), Text (TF-IDF): cosine with q | Random (= class prior), Popularity, Text (TF-IDF): cosine with the centroid of the seed papers |
| Repeats | 5 random splits (random seeds 0–4), mean ± sd | 5 random splits (random seeds 0–4), mean ± sd |

Leakage control: hidden references are removed from the graph before any ranking; test queries/labels are never used for β selection; in Exp 2 seed papers are drawn only from the seed paper pool. Exp 2 is transductive - all papers and citations (not labels) are visible to every method.
Ties in scores are broken uniformly at random (fixed random seeds).

## References and external code
[1] A. K. McCallum, K. Nigam, J. Rennie, and K. Seymore, “Automating the construction of internet portals with machine learning,” Information Retrieval, vol. 3, no. 2, pp. 127–163, 2000.
[2] P. Sen, G. Namata, M. Bilgic, L. Getoor, B. Gallagher, and T. Eliassi-Rad, “Collective classification in network data,” AI Magazine, vol. 29, no. 3, pp. 93–106, 2008.
[3] L. Page, S. Brin, R. Motwani, and T. Winograd, “The PageRank citation ranking: Bringing order to the web,” Stanford InfoLab, Tech. Rep., 1999.
[4] T. H. Haveliwala, “Topic-sensitive PageRank,” in Proc. 11th Int. World Wide Web Conf. (WWW), 2002, pp. 517–526.
[5] H. Tong, C. Faloutsos, and J.-Y. Pan, “Fast random walk with restart and its applications,” in Proc. 6th IEEE Int. Conf. Data Mining (ICDM), 2006, pp. 613–622.
[6] J. Leskovec, A. Rajaraman, and J. D. Ullman, Mining of Massive Datasets, 3rd ed. Cambridge, U.K.: Cambridge Univ. Press, 2020.
[7] S. Lee, “Data Mining: Link Analysis (DM_11),” lecture note, Ajou University, 2026.
[8] A. A. Hagberg, D. A. Schult, and P. J. Swart, “Exploring network structure, dynamics, and function using NetworkX,” in Proc. 7th Python in Science Conf. (SciPy), 2008, pp. 11–15.
[9] T. N. Kipf, “pygcn: Graph convolutional networks in PyTorch,” GitHub repository. [Online]. Available: https://github.com/tkipf/pygcn (Cora data mirror, accessed Nov. 28, 2026).
[10] K. Järvelin and J. Kekäläinen, “Cumulated gain-based evaluation of IR techniques,” ACM Trans. Inf. Syst., vol. 20, no. 4, pp. 422–446, 2002.
[11] F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945.
[12] C. R. Harris et al., “Array programming with NumPy,” Nature, vol. 585, pp. 357–362, 2020.
[13] P. Virtanen et al., “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” Nature Methods, vol. 17, pp. 261–272, 2020.

External code: none copied. NumPy/SciPy/pandas/matplotlib are used as libraries; NetworkX is used
only in `tests/` to cross-check our PageRank implementation.

## AI-use statement
Our team used Anthropic Claude Opus 5.5 from 2026-11-28 to 2026-12-05. It was utilized to propose the experimental design, write the experimental code (src/, experiments/, scripts/, tests/), and draft Chapters 2, 3, and 4 of this report. We verified the outputs through unit tests against lecture examples and NetworkX, cross-checked the tabular values against the original result files, and validated the outputs using test code, correcting any coding and interpretation errors. We also confirmed that the references actually exist and contain the cited content. Our team takes full responsibility for the submitted work.
