set -euo pipefail
cd "$(dirname "$0")"
python scripts/download_data.py
python -m pytest -q tests
python experiments/exp1_citation_recommendation.py
python experiments/exp2_topic_ranking.py
python experiments/make_tables_figures.py  # results/tables/*, figures/*
python experiments/make_pipeline_figure.py   # figures/fig_pipeline.png
