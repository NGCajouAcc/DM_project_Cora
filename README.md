PageRank, Personalized PageRank, RWR iteration

## Author
202322232 남기찬

## Overview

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

## How To Run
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
* **Dataset:** Cora (LINQS release) (https://linqs.org/datasets/) (Original source: McCallum et al. [1]; LINQS release described in Sen et al. [2].)
* **Official URL:** <https://linqs-data.soe.ucsc.edu/public/datasets/cora/cora.zip> (`python scripts/download_data.py` downloads from LINQS and falls back to a verbatim mirror of the same two files (<https://github.com/tkipf/pygcn/tree/master/data/cora>))
* **Format:** `cora.content` = `<paper_id> <1433 binary word attributes> <class>`;
  `cora.cites` = `<cited paper id> <citing paper id>` (edge direction citing → cited).

## Preprocessing
1. Map paper ids to indices 0…2707; build the directed adjacency matrix (citing → cited).
2. Build an undirected (symmetrised, binary) view as an alternative graph.
3. Column-stochastic transition matrix `M[j, i] = 1/outdeg(i)`; dead ends (486 papers that cite
   nothing inside the corpus) keep an all-zero column — their mass is re-inserted through the
   teleport vector (DM_11 p. 40).
4. TF-IDF weighting of the word vectors — used **only** by the Text (TF-IDF) baseline.