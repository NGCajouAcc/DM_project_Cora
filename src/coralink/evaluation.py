from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .data import adjacency


@dataclass
class CitationSplit:
    train_edges: np.ndarray
    val_q: np.ndarray
    val_target: np.ndarray
    test_q: np.ndarray
    test_target: np.ndarray


def citation_split(n: int, edges: np.ndarray, n_val: int, n_test: int, seed: int,
                   min_outdeg: int = 2) -> CitationSplit:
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
    a = adjacency(n, train_edges)
    rows = []
    for q in queries:
        rows.append(np.union1d(a[q].indices, [q]))
    indptr = np.cumsum([0] + [len(r) for r in rows])
    return sp.csr_matrix((np.ones(indptr[-1]), np.concatenate(rows), indptr), shape=(len(queries), n))


def popularity_scores(n: int, train_edges: np.ndarray) -> np.ndarray:
    return np.bincount(train_edges[:, 1], minlength=n).astype(float)


def tfidf_matrix(words: sp.csr_matrix) -> sp.csr_matrix:
    n = words.shape[0]
    df = np.asarray((words > 0).sum(axis=0)).ravel()
    idf = np.log(n / np.maximum(df, 1))
    x = words @ sp.diags(idf)
    norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    return (sp.diags(1.0 / np.maximum(norm, 1e-12)) @ x).tocsr()


def text_scores(tfidf: sp.csr_matrix, query_rows: list[np.ndarray]) -> np.ndarray:
    cols = []
    for rows in query_rows:
        centroid = np.asarray(tfidf[np.asarray(rows)].mean(axis=0)).ravel()
        cols.append(tfidf @ centroid)
    return np.column_stack(cols)


def ranks_and_topk(scores: np.ndarray, excl: sp.csr_matrix, targets: np.ndarray,
                   rng: np.random.Generator, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    n, nq = scores.shape
    ranks = np.empty(nq)
    top = np.empty((nq, k), dtype=np.int64)
    for j in range(nq):
        s = scores[:, j].copy()
        s[excl[j].indices] = -np.inf
        tie = rng.random(n)
        order = np.lexsort((tie, -s))
        top[j] = order[:k]
        t = targets[j]
        ranks[j] = np.flatnonzero(order == t)[0] + 1 if np.isfinite(s[t]) else np.inf
    return ranks, top


def target_ranks(scores: np.ndarray, excl: sp.csr_matrix, targets: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    return ranks_and_topk(scores, excl, targets, rng)[0]


def coverage_at_k(top: np.ndarray, n: int) -> float:
    return len(np.unique(top)) / n


def rank_metrics(ranks: np.ndarray, ks=(5, 10, 20)) -> dict:
    m = {}
    for k in ks:
        hit = ranks <= k
        m[f"Recall@{k}"] = hit.mean()
        m[f"NDCG@{k}"] = np.where(hit, 1.0 / np.log2(ranks + 1), 0.0).mean()
    m["MRR"] = np.where(np.isfinite(ranks), 1.0 / ranks, 0.0).mean()
    return m