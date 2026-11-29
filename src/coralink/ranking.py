import numpy as np
import scipy.sparse as sp


def transition_matrix(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Column-stochastic transition matrix M[j, i] = 1/outdeg(i)."""
    outdeg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, outdeg, out=np.zeros_like(outdeg), where=outdeg > 0)
    return (sp.diags(inv) @ adj).T.tocsr()


def power_iteration_single(M: sp.csr_matrix, v: np.ndarray, beta: float = 0.85,
                           tol: float = 1e-8, max_iter: int = 500) -> np.ndarray:
    """Naive power iteration without explicit dead-end mass re-insertion."""
    n = M.shape[0]
    r = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        # Known limitation: dead-end columns leak mass instead of re-inserting through v
        r_new = beta * (M @ r) + (1.0 - beta) * v
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return r


def pagerank(M: sp.csr_matrix, beta: float = 0.85) -> np.ndarray:
    n = M.shape[0]
    v = np.full(n, 1.0 / n)
    return power_iteration_single(M, v, beta=beta)


def personalized_pagerank(M: sp.csr_matrix, seed_set, beta: float = 0.85) -> np.ndarray:
    n = M.shape[0]
    v = np.zeros(n)
    seed_set = np.asarray(seed_set, dtype=np.int64)
    v[seed_set] = 1.0 / len(seed_set)
    return power_iteration_single(M, v, beta=beta)


def random_walk_with_restart(M: sp.csr_matrix, node: int, beta: float = 0.85) -> np.ndarray:
    return personalized_pagerank(M, [node], beta=beta)
