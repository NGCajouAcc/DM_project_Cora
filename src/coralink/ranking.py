from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


def transition_matrix(adj: sp.csr_matrix) -> sp.csr_matrix:
    outdeg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, outdeg, out=np.zeros_like(outdeg), where=outdeg > 0)
    return (sp.diags(inv) @ adj).T.tocsr()


@dataclass
class PowerIterResult:
    scores: np.ndarray  # (N, Q)
    iterations: int
    seconds: float


def power_iteration(M: sp.csr_matrix, V: np.ndarray, beta: float,
                    tol: float = 1e-12, max_iter: int = 1000) -> PowerIterResult:
    V = np.asarray(V, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    n, q = V.shape
    R = np.full((n, q), 1.0 / n, dtype=np.float64)
    t0 = time.perf_counter()
    it = 0
    for it in range(1, max_iter + 1):
        R_new = beta * (M @ R)
        R_new += (1.0 - R_new.sum(axis=0, keepdims=True)) * V
        delta = np.abs(R_new - R).sum(axis=0).max()
        R = R_new
        if delta < tol:
            break
    return PowerIterResult(R, it, time.perf_counter() - t0)


def pagerank(M: sp.csr_matrix, beta: float, **kw) -> PowerIterResult:
    n = M.shape[0]
    return power_iteration(M, np.full((n, 1), 1.0 / n), beta, **kw)


def teleport_matrix(n: int, seed_sets: list[np.ndarray]) -> np.ndarray:
    V = np.zeros((n, len(seed_sets)))
    for k, s in enumerate(seed_sets):
        s = np.asarray(s, dtype=np.int64)
        V[s, k] = 1.0 / len(s)
    return V


def personalized_pagerank(M, seed_sets, beta, **kw) -> PowerIterResult:
    return power_iteration(M, teleport_matrix(M.shape[0], seed_sets), beta, **kw)


def random_walk_with_restart(M, nodes, beta, **kw) -> PowerIterResult:
    return power_iteration(M, teleport_matrix(M.shape[0], [[q] for q in nodes]), beta, **kw)
