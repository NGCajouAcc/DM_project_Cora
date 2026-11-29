import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coralink.data import adjacency, load_cora
from coralink.ranking import pagerank, personalized_pagerank, random_walk_with_restart, transition_matrix


def eval_ranks(ranks):
    return {
        "Recall@10": float((ranks <= 10).mean()),
        "MRR": float((1.0 / ranks).mean()),
    }


def main():
    t0 = time.time()
    cora = load_cora()
    n = cora.n
    print(f"Loaded Cora: N={n}, E={len(cora.edges)}, classes={len(cora.label_names)}")

    rng = np.random.default_rng(0)
    outdeg = np.bincount(cora.edges[:, 0], minlength=n)
    eligible = np.flatnonzero(outdeg >= 2)
    queries = rng.choice(eligible, size=200, replace=False)

    hidden_idx = []
    for q in queries:
        cand = np.flatnonzero(cora.edges[:, 0] == q)
        hidden_idx.append(rng.choice(cand))
    hidden_idx = np.array(hidden_idx)
    keep = np.ones(len(cora.edges), bool)
    keep[hidden_idx] = False
    train_edges = cora.edges[keep]
    targets = cora.edges[hidden_idx, 1]

    A = adjacency(n, train_edges)
    M = transition_matrix(A)
    beta = 0.85

    pr_score = pagerank(M, beta=beta)
    pop_score = np.bincount(train_edges[:, 1], minlength=n).astype(float)

    ranks_pop, ranks_pr, ranks_ppr, ranks_rwr = [], [], [], []
    for q, t in zip(queries, targets):
        known = train_edges[train_edges[:, 0] == q, 1]
        ppr_score = personalized_pagerank(M, known, beta=beta)
        rwr_score = random_walk_with_restart(M, int(q), beta=beta)

        excl = set(known.tolist()) | {int(q)}
        for score_vec, bucket in (
            (pop_score, ranks_pop),
            (pr_score, ranks_pr),
            (ppr_score, ranks_ppr),
            (rwr_score, ranks_rwr),
        ):
            s = score_vec.copy()
            for idx_ex in excl:
                s[idx_ex] = -np.inf
            rank = int((s > s[t]).sum()) + 1
            bucket.append(rank)

    for name, r in (
        ("Popularity", np.array(ranks_pop)),
        ("PR (dir, 0.85)", np.array(ranks_pr)),
        ("PPR (dir, 0.85)", np.array(ranks_ppr)),
        ("RWR (dir, 0.85)", np.array(ranks_rwr)),
    ):
        print(f"{name:18s}: {eval_ranks(r)}")
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
