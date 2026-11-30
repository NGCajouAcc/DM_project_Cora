from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coralink.data import adjacency, load_cora  # noqa: E402
from coralink.evaluation import precision_ndcg_binary, tfidf_matrix  # noqa: E402
from coralink.ranking import pagerank, personalized_pagerank, transition_matrix  # noqa: E402

BETAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
SEED_SIZES = [1, 2, 5, 10, 20]
GRAPHS = {"directed": False, "undirected": True}
SELECT_METRIC = "P@50"


def stratified_pools(labels, rng, fr=(0.4, 0.2, 0.4)):
    pools = {"seed": [], "val": [], "test": []}
    for c in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == c))
        a = int(round(fr[0] * len(idx)))
        b = a + int(round(fr[1] * len(idx)))
        pools["seed"] += list(idx[:a]); pools["val"] += list(idx[a:b]); pools["test"] += list(idx[b:])
    return {k: np.array(sorted(v)) for k, v in pools.items()}


def evaluate(scores, pool, labels, c, rng):
    s = scores[pool]
    order = pool[np.lexsort((rng.random(len(pool)), -s))]
    return precision_ndcg_binary(order, labels == c)


def main(args):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    cora = load_cora()
    n, y = cora.n, cora.labels
    tfidf = tfidf_matrix(cora.words)
    pop = np.bincount(cora.edges[:, 1], minlength=n).astype(float)
    rows = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(rep)
        pools = stratified_pools(y, rng)
        # seed sets: (class, k, draw)
        sets, meta = [], []
        for c in range(len(cora.label_names)):
            cand = pools["seed"][y[pools["seed"]] == c]
            for k in SEED_SIZES:
                for d in range(args.draws):
                    sets.append(rng.choice(cand, size=k, replace=False)); meta.append((c, k, d))

        def log(method, graph, beta, score_cols):
            erng = np.random.default_rng(10_000 + rep)
            for j, (c, k, d) in enumerate(meta):
                col = score_cols[:, j] if score_cols.shape[1] > 1 else score_cols[:, 0]
                for part in ("val", "test"):
                    m = evaluate(col, pools[part], y, c, erng)
                    rows.append(dict(rep=rep, method=method, graph=graph, beta=beta, part=part,
                                     cls=cora.label_names[c], k=k, draw=d, **m))

        log("Random", "-", None, np.random.default_rng(rep).random((n, 1)))
        log("Popularity", "-", None, pop[:, None])
        cents = np.column_stack([tfidf @ np.asarray(tfidf[s].mean(axis=0)).ravel() for s in sets])
        log("Text (TF-IDF)", "-", None, cents)
        for gname, und in GRAPHS.items():
            M = transition_matrix(adjacency(n, cora.edges, undirected=und))
            for beta in BETAS:
                log("PR", gname, beta, pagerank(M, beta).scores)
                # k = 1 columns are RWR, k >= 2 are PPR (same routine, teleport over the seed set)
                log("PPR/RWR", gname, beta, personalized_pagerank(M, sets, beta).scores)
        print(f"rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    df["method"] = np.where((df.method == "PPR/RWR") & (df.k == 1), "RWR",
                            np.where(df.method == "PPR/RWR", "PPR", df.method))
    df.to_csv(out / "exp2_topic_ranking_all.csv", index=False)
    (out / "exp2_config.json").write_text(json.dumps(vars(args) | {
        "betas": BETAS, "seed_sizes": SEED_SIZES, "select_metric": SELECT_METRIC,
        "pools": "seed 40% / val 20% / test 40%, stratified"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    main(ap.parse_args())
