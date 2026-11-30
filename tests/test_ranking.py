import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coralink.data import adjacency, load_cora
from coralink.ranking import pagerank, personalized_pagerank, random_walk_with_restart, transition_matrix


def _nx_scores(n, edges, beta, pers=None):
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(map(tuple, edges))
    p = None if pers is None else {i: float(pers[i]) for i in range(n)}
    d = nx.pagerank(g, alpha=beta, personalization=p, tol=1e-13, max_iter=1000)
    return np.array([d[i] for i in range(n)])


def test_course_example_spider_trap():
    # DM_11 p.33: beta=0.8 -> [7/33, 5/33, 21/33]
    edges = np.array([[0, 0], [0, 1], [1, 0], [1, 2], [2, 2]])
    M = transition_matrix(adjacency(3, edges))
    r = pagerank(M, 0.8, tol=1e-14).scores[:, 0]
    assert np.allclose(r, [7 / 33, 5 / 33, 21 / 33], atol=1e-9)


def test_course_example_topic_specific():
    # DM_11 p.46: S={1}, beta=0.8 -> [0.294, 0.118, 0.327, 0.261]
    edges = np.array([[0, 1], [0, 2], [1, 0], [2, 3], [3, 2]])
    M = transition_matrix(adjacency(4, edges))
    r = random_walk_with_restart(M, [0], 0.8, tol=1e-14).scores[:, 0]
    assert np.allclose(r, [0.294, 0.118, 0.327, 0.261], atol=1.5e-3)


def test_matches_networkx_on_cora():
    cora = load_cora()
    n, edges = cora.n, cora.edges
    M = transition_matrix(adjacency(n, edges))
    for beta in (0.5, 0.85):
        ours = pagerank(M, beta, tol=1e-13).scores[:, 0]
        assert np.abs(ours - _nx_scores(n, edges, beta)).max() < 1e-9
    seeds = [np.array([0, 10, 20]), np.array([5])]
    res = personalized_pagerank(M, seeds, 0.85, tol=1e-13).scores
    for k, s in enumerate(seeds):
        pers = np.zeros(n)
        pers[s] = 1.0 / len(s)
        assert np.abs(res[:, k] - _nx_scores(n, edges, 0.85, pers)).max() < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
