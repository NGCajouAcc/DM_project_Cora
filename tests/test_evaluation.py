# for sanity test
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coralink.evaluation import precision_ndcg_binary, rank_metrics, target_ranks  # noqa: E402


def test_binary_metrics_perfect_ranking_on_a_pool():
    relevant = np.zeros(10, bool)
    relevant[[0, 1, 2, 8, 9]] = True
    pool_order = np.array([0, 1, 2, 3, 4]) 
    m = precision_ndcg_binary(pool_order, relevant, ks=(3, 5))
    assert np.isclose(m["AP"], 1.0)
    assert np.isclose(m["NDCG@3"], 1.0) and np.isclose(m["NDCG@5"], 1.0)
    assert np.isclose(m["P@3"], 1.0) and np.isclose(m["P@5"], 0.6)


def test_binary_metrics_worst_ranking():
    relevant = np.zeros(4, bool)
    relevant[3] = True
    m = precision_ndcg_binary(np.array([0, 1, 2, 3]), relevant, ks=(2,))
    assert m["P@2"] == 0 and m["NDCG@2"] == 0
    assert np.isclose(m["AP"], 0.25)


def test_target_rank_excludes_and_breaks_ties():
    scores = np.ones((5, 1))
    excl = sp.csr_matrix(([1.0], ([0], [0])), shape=(1, 5))
    rng = np.random.default_rng(0)
    ranks = [target_ranks(scores, excl, np.array([3]), rng)[0] for _ in range(4000)]
    assert set(ranks) == {1, 2, 3, 4}
    assert abs(np.mean(ranks) - 2.5) < 0.1
    r = target_ranks(scores, excl, np.array([0]), rng)
    assert np.isinf(r[0]) and rank_metrics(r)["MRR"] == 0
