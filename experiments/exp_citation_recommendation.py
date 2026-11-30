from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coralink.data import adjacency, load_cora
from coralink.evaluation import (citation_split, coverage_at_k, exclusion_mask, popularity_scores,
                                 rank_metrics, ranks_and_topk, text_scores, tfidf_matrix)
from coralink.ranking import pagerank, personalized_pagerank, random_walk_with_restart, transition_matrix

BETAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
SELECT_METRIC = "NDCG@10"
REPORT_METRICS = ["Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20",
                  "MRR", "Coverage@10", "ms_per_query"]


def known_refs(train_edges, queries):
    return [train_edges[train_edges[:, 0] == q, 1] for q in queries]


def main(args):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    cora = load_cora()
    n = cora.n
    tfidf = tfidf_matrix(cora.words)

    grid_rows, chosen_rows = [], []
    for rep in range(args.repeats):
        sp_ = citation_split(n, cora.edges, args.n_val, args.n_test, seed=rep)
        allq = np.concatenate([sp_.val_q, sp_.test_q])
        nv = len(sp_.val_q)
        excl_all = exclusion_mask(n, sp_.train_edges, allq)
        excl = {"val": excl_all[:nv], "test": excl_all[nv:]}
        tg = {"val": sp_.val_target, "test": sp_.test_target}
        refs = known_refs(sp_.train_edges, allq)
        pop = popularity_scores(n, sp_.train_edges)

        def record(method, beta, scores, iters=np.nan, seconds=np.nan):
            if scores.shape[1] == 1:
                scores = np.repeat(scores, len(allq), axis=1)
            for part, sl in (("val", slice(0, nv)), ("test", slice(nv, None))):
                rng = np.random.default_rng(1000 + rep)
                r, top = ranks_and_topk(scores[:, sl], excl[part], tg[part], rng, k=10)
                m = rank_metrics(r)
                m["Coverage@10"] = coverage_at_k(top, n)
                grid_rows.append(dict(rep=rep, graph="directed", method=method, beta=beta, part=part,
                                      iterations=iters, ms_per_query=1000 * seconds / len(allq), **m))

        def record_walk(method, beta, res):
            record(method, beta, res.scores, res.iterations, res.seconds)

        rng0 = np.random.default_rng(rep)
        record("Random", None, rng0.random((n, len(allq))))
        record("Popularity", None, pop[:, None])
        record("Text (TF-IDF)", None, text_scores(tfidf, [[q] for q in allq]))

        M = transition_matrix(adjacency(n, sp_.train_edges))
        for beta in BETAS:
            record_walk("PR", beta, pagerank(M, beta))
            record_walk("PPR", beta, personalized_pagerank(M, refs, beta))
            record_walk("RWR", beta, random_walk_with_restart(M, allq, beta))

        g = pd.DataFrame([r for r in grid_rows if r["rep"] == rep])
        for method, sub in g[g.method.isin(["PR", "PPR", "RWR"])].groupby("method"):
            v = sub[sub.part == "val"].sort_values([SELECT_METRIC, "beta"], ascending=[False, True])
            chosen_rows.append(dict(rep=rep, method=method, graph="directed",
                                    beta=float(v.iloc[0]["beta"]), val_score=float(v.iloc[0][SELECT_METRIC])))
        print(f"rep {rep} done")

    grid_df = pd.DataFrame(grid_rows)
    sel_df = pd.DataFrame(chosen_rows)
    grid_df.to_csv(out / "exp1_beta_grid.csv", index=False)
    sel_df.to_csv(out / "exp1_selected_beta.csv", index=False)

    test_base = grid_df[(grid_df.part == "test") & (~grid_df.method.isin(["PR", "PPR", "RWR"]))]
    test_alg = grid_df[grid_df.part == "test"].merge(sel_df[["rep", "method", "graph", "beta"]],
                                                     on=["rep", "method", "graph", "beta"])
    test_df = pd.concat([test_base, test_alg])
    order = ["Random", "Popularity", "Text (TF-IDF)", "PR", "PPR", "RWR"]
    agg = test_df.groupby("method")[REPORT_METRICS].agg(["mean", "std"]).reindex(order)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "beta_selected", sel_df.groupby("method")["beta"].agg(
        lambda b: ",".join(f"{x:g}" for x in b)).reindex(order))
    agg.insert(0, "repeats", args.repeats)
    agg.to_csv(out / "exp1_test_summary.csv")

    show = ["Recall@10", "NDCG@10", "MRR", "Coverage@10"]
    table = pd.DataFrame({m: [f"{a:.3f} ± {b:.3f}" for a, b in zip(agg[f"{m}_mean"], agg[f"{m}_std"])]
                          for m in show}, index=agg.index)
    table["beta"] = agg["beta_selected"].fillna("-")
    print(f"\nTest ({args.n_test} queries x {args.repeats} repeats, directed graph, mean ± std)")
    print(table.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=400)
    t0 = time.time()
    main(ap.parse_args())
    print(f"finished in {time.time() - t0:.1f}s")