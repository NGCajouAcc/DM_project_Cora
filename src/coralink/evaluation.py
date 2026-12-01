from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .data import adjacency


# --------------------------------------------------------------------------- #
# Exp 1: held-out citation split (leave-one-reference-out)
# --------------------------------------------------------------------------- #
@dataclass
class CitationSplit:
    train_edges: np.ndarray
    val_q: np.ndarray
    val_target: np.ndarray
    test_q: np.ndarray
    test_target: np.ndarray


def citation_split(n: int, edges: np.ndarray, n_val: int, n_test: int, seed: int,
                   min_outdeg: int = 2) -> CitationSplit:
    """Pick disjoint validation/test query papers among papers citing >= min_outdeg papers,
    hide ONE random reference per query, and remove all hidden edges from the graph.
    Every query therefore keeps >= 1 known reference (its PPR seed set)."""
    rng = np.random.default_rng(seed)
    outdeg = np.bincount(edges[:, 0], minlength=n)
    eligible = np.flatnonzero(outdeg >= min_outdeg)
    q = rng.choice(eligible, size=n_val + n_test, replace=False)
    hidden_idx = []
    for p in q:
        cand = np.flatnonzero(edges[:, 0] == p)
        hidden_idx.append(rng.choice(cand))
    hidden_idx = np.array(hidden_idx)
    keep = np.ones(len(edges), bool)
    keep[hidden_idx] = False
    tgt = edges[hidden_idx, 1]
    return CitationSplit(edges[keep], q[:n_val], tgt[:n_val], q[n_val:], tgt[n_val:])


def exclusion_mask(n: int, train_edges: np.ndarray, queries: np.ndarray) -> sp.csr_matrix:
    """Candidates that are never recommended for query q: q itself and the papers q already
    cites in the training graph (its known references). Papers that cite q are NOT excluded:
    Cora contains 151 mutually-citing pairs, so 'newer papers cannot be cited' does not hold."""
    a = adjacency(n, train_edges)
    rows = []
    for q in queries:
        rows.append(np.union1d(a[q].indices, [q]))
    indptr = np.cumsum([0] + [len(r) for r in rows])
    return sp.csr_matrix((np.ones(indptr[-1]), np.concatenate(rows), indptr), shape=(len(queries), n))


# --------------------------------------------------------------------------- #
# Baselines (not counted as course algorithms)
# --------------------------------------------------------------------------- #
def popularity_scores(n: int, train_edges: np.ndarray) -> np.ndarray:
    """Citation count (in-degree) in the training graph."""
    return np.bincount(train_edges[:, 1], minlength=n).astype(float)


def tfidf_matrix(words: sp.csr_matrix) -> sp.csr_matrix:
    """Row-L2-normalised TF-IDF of the binary Cora word vectors (idf = log(N / df))."""
    n = words.shape[0]
    df = np.asarray((words > 0).sum(axis=0)).ravel()
    idf = np.log(n / np.maximum(df, 1))
    x = words @ sp.diags(idf)
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return (sp.diags(1.0 / np.maximum(norm, 1e-12)) @ x).tocsr()


def text_scores(tfidf: sp.csr_matrix, query_rows: list[np.ndarray]) -> np.ndarray:
    """Cosine similarity between each candidate and the mean TF-IDF vector of the query set.
    Returns (N, Q)."""
    cols = []
    for rows in query_rows:
        centroid = np.asarray(tfidf[np.asarray(rows)].mean(axis=0)).ravel()
        cols.append(tfidf @ centroid)
    return np.column_stack(cols)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def target_ranks(scores: np.ndarray, excl: sp.csr_matrix, targets: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """1-based rank of each query's hidden target among allowed candidates.
    scores: (N, Q). Ties are broken uniformly at random. Excluded target -> rank = inf."""
    n, nq = scores.shape
    ranks = np.empty(nq)
    for k in range(nq):
        s = scores[:, k].copy()
        s[excl[k].indices] = -np.inf
        t = targets[k]
        if not np.isfinite(s[t]):
            ranks[k] = np.inf
            continue
        tie = rng.random(n)
        greater = (s > s[t]).sum()
        equal = ((s == s[t]) & (tie < tie[t])).sum()
        ranks[k] = 1 + greater + equal
    return ranks


def top_k(scores: np.ndarray, excl: sp.csr_matrix, k: int, rng) -> np.ndarray:
    out = np.empty((scores.shape[1], k), dtype=np.int64)
    for j in range(scores.shape[1]):
        s = scores[:, j].copy()
        s[excl[j].indices] = -np.inf
        order = np.lexsort((rng.random(len(s)), -s))
        out[j] = order[:k]
    return out


def rank_metrics(ranks: np.ndarray, ks=(5, 10, 20)) -> dict:
    """Single relevant item per query: Recall@K (= hit rate), NDCG@K, MRR."""
    m = {}
    for k in ks:
        hit = ranks <= k
        m[f"Recall@{k}"] = hit.mean()
        m[f"NDCG@{k}"] = np.where(hit, 1.0 / np.log2(ranks + 1), 0.0).mean()
    m["MRR"] = np.where(np.isfinite(ranks), 1.0 / ranks, 0.0).mean()
    return m


def precision_ndcg_binary(order: np.ndarray, relevant: np.ndarray, ks=(10, 50, 100)) -> dict:
    """For Exp 2: order = ranked node indices, relevant = boolean array over nodes."""
    rel = relevant[order].astype(float)
    m = {}
    n_rel = int(relevant.sum())
    for k in ks:
        gains = rel[:k] / np.log2(np.arange(2, k + 2))
        ideal = (1.0 / np.log2(np.arange(2, min(k, n_rel) + 2))).sum()
        m[f"P@{k}"] = rel[:k].mean()
        m[f"NDCG@{k}"] = gains.sum() / ideal if ideal > 0 else 0.0
    # average precision over the full ranking
    hits = np.cumsum(rel)
    m["AP"] = (hits / np.arange(1, len(rel) + 1) * rel).sum() / max(n_rel, 1)
    return m
