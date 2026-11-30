from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coralink.data import adjacency, load_cora  # noqa: E402
from coralink.evaluation import (citation_split, exclusion_mask, popularity_scores,  # noqa: E402
                                 rank_metrics, target_ranks, text_scores, tfidf_matrix, top_k)
from coralink.ranking import (pagerank, personalized_pagerank,  # noqa: E402
                              random_walk_with_restart, transition_matrix)

BETAS = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
GRAPHS = {"directed": False, "undirected": True}
SELECT_METRIC = "NDCG@10"


def known_refs(train_edges, queries):
    return [train_edges[train_edges[:, 0] == q, 1] for q in queries]


def main(args):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    cora = load_cora()
    n = cora.n
    tfidf = tfidf_matrix(cora.words)

    grid_rows, perq_rows, equiv_rows, runtime_rows, chosen_rows = [], [], [], [], []
    for rep in range(args.repeats):
        sp_ = citation_split(n, cora.edges, args.n_val, args.n_test, seed=rep)
        qs = {"val": sp_.val_q, "test": sp_.test_q}
        tg = {"val": sp_.val_target, "test": sp_.test_target}
        allq = np.concatenate([qs["val"], qs["test"]])
        excl_all = exclusion_mask(n, sp_.train_edges, allq)
        nv = len(qs["val"])
        excl = {"val": excl_all[:nv], "test": excl_all[nv:]}
        refs = known_refs(sp_.train_edges, allq)
        has_inlink = np.isin(allq, sp_.train_edges[:, 1])
        train_set = set(map(tuple, sp_.train_edges.tolist()))
        tgt_all = np.concatenate([tg["val"], tg["test"]])
        target_cites_q = np.array([(int(t), int(q)) in train_set for q, t in zip(allq, tgt_all)])
        n_known = np.array([len(r) for r in refs])
        tgt_pop = popularity_scores(n, sp_.train_edges)

        def record(method, graph, beta, scores, rt=None, it=None):
            """scores: (N, |allq|) or (N, 1) for query-independent methods."""
            if scores.shape[1] == 1:
                scores = np.repeat(scores, len(allq), axis=1)
            res = {}
            for part, sl in (("val", slice(0, nv)), ("test", slice(nv, None))):
                rng = np.random.default_rng(1000 + rep)
                r = target_ranks(scores[:, sl], excl[part], tg[part], rng)
                m = rank_metrics(r)
                tops = top_k(scores[:, sl], excl[part], 10, np.random.default_rng(2000 + rep))
                m["Coverage@10"] = len(np.unique(tops)) / n
                grid_rows.append(dict(rep=rep, graph=graph, method=method, beta=beta, part=part, **m))
                res[part] = r
            if rt is not None:
                runtime_rows.append(dict(rep=rep, graph=graph, method=method, beta=beta,
                                         seconds_total=rt, n_queries=len(allq), iterations=it))
            return res

        cache = {}
        rng0 = np.random.default_rng(rep)
        cache[("random", "-", None)] = record("Random", "-", None, rng0.random((n, len(allq))))
        cache[("pop", "-", None)] = record("Popularity", "-", None, tgt_pop[:, None])
        cache[("text", "-", None)] = record("Text (TF-IDF)", "-", None,
                                            text_scores(tfidf, [[q] for q in allq]))

        for gname, und in GRAPHS.items():
            M = transition_matrix(adjacency(n, sp_.train_edges, undirected=und))
            for beta in BETAS:
                pr = pagerank(M, beta)
                cache[("PR", gname, beta)] = record("PR", gname, beta, pr.scores, pr.seconds, pr.iterations)
                ppr = personalized_pagerank(M, refs, beta)
                cache[("PPR", gname, beta)] = record("PPR", gname, beta, ppr.scores, ppr.seconds, ppr.iterations)
                rwr = random_walk_with_restart(M, allq, beta)
                cache[("RWR", gname, beta)] = record("RWR", gname, beta, rwr.scores, rwr.seconds, rwr.iterations)

                if beta == args.equiv_beta:
                    tie = np.random.default_rng(7).random(n)
                    for j in range(nv, len(allq)):
                        mask = np.ones(n, bool)
                        mask[excl_all[j].indices] = False
                        cand = np.flatnonzero(mask)
                        a, b = ppr.scores[cand, j], rwr.scores[cand, j]
                        t_j = tg["test"][j - nv]
                        ta = set(cand[np.lexsort((tie[cand], -a))[:10]])
                        tb = set(cand[np.lexsort((tie[cand], -b))[:10]])
                        degenerate = np.ptp(a) == 0 or np.ptp(b) == 0
                        rho = np.nan if degenerate else stats.spearmanr(a, b).statistic
                        if a.max() == 0 or b.max() == 0:
                            diff = 0.0 if a.max() == b.max() else 1.0
                        else:
                            an, bn = a / a.max(), b / b.max()
                            keep = (an > 1e-6) | (bn > 1e-6)
                            diff = np.abs(an[keep] - bn[keep]).max()
                        equiv_rows.append(dict(rep=rep, graph=gname, beta=beta, query=int(allq[j]),
                                               q_has_inlink=bool(has_inlink[j]), spearman=rho,
                                               top10_overlap=len(ta & tb) / 10, max_rel_diff=diff,
                                               reachable_candidates=int((a > 0).sum()),
                                               target_reachable=bool(ppr.scores[t_j, j] > 0)))

        g = pd.DataFrame([r for r in grid_rows if r["rep"] == rep])
        for (method, gname), sub in g[g.method.isin(["PR", "PPR", "RWR"])].groupby(["method", "graph"]):
            v = sub[sub.part == "val"].sort_values([SELECT_METRIC, "beta"], ascending=[False, True])
            best = float(v.iloc[0]["beta"])
            chosen_rows.append(dict(rep=rep, method=method, graph=gname, beta=best,
                                    val_score=float(v.iloc[0][SELECT_METRIC])))
        test_q = qs["test"]
        for key, res in cache.items():
            m, gname, beta = key
            if m in ("PR", "PPR", "RWR"):
                sel = [c for c in chosen_rows if c["rep"] == rep and c["method"] == m and c["graph"] == gname]
                if not sel or sel[0]["beta"] != beta:
                    continue
            name = {"random": "Random", "pop": "Popularity", "text": "Text (TF-IDF)"}.get(m, m)
            for i, q in enumerate(test_q):
                j = nv + i
                perq_rows.append(dict(rep=rep, method=name, graph=gname, beta=beta, query=int(q),
                                      target=int(tg["test"][i]), rank=res["test"][i],
                                      n_known_refs=int(n_known[j]), q_has_inlink=bool(has_inlink[j]),
                                      target_citations=int(tgt_pop[tg["test"][i]]),
                                      target_cites_q=bool(target_cites_q[j])))
        print(f"rep {rep} done", flush=True)

    pd.DataFrame(grid_rows).to_csv(out / "exp1_beta_grid.csv", index=False)
    pd.DataFrame(perq_rows).to_csv(out / "exp1_test_per_query.csv", index=False)
    pd.DataFrame(equiv_rows).to_csv(out / "exp1_ppr_rwr_equivalence.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(out / "exp1_runtime.csv", index=False)
    pd.DataFrame(chosen_rows).to_csv(out / "exp1_selected_beta.csv", index=False)
    (out / "exp1_config.json").write_text(json.dumps(vars(args) | {"betas": BETAS,
                                                                    "select_metric": SELECT_METRIC}, indent=2),
                                         encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--equiv-beta", type=float, default=0.85)
    t0 = time.time()
    main(ap.parse_args())
    print(f"finished in {time.time() - t0:.1f}s")
