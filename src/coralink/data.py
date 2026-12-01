from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


@dataclass
class Cora:
    paper_ids: np.ndarray          # original paper ids, index i -> paper id
    labels: np.ndarray             # int class index per node
    label_names: list[str]
    words: sp.csr_matrix           # (N, 1433) binary bag-of-words
    edges: np.ndarray              # (E, 2) int array of (citing, cited) node indices

    @property
    def n(self) -> int:
        return len(self.paper_ids)


def load_cora(raw_dir: Path | str = RAW_DIR) -> Cora:
    raw_dir = Path(raw_dir)
    content = pd.read_csv(raw_dir / "cora.content", sep="\t", header=None)
    paper_ids = content[0].to_numpy()
    label_names = sorted(content.iloc[:, -1].unique())
    labels = content.iloc[:, -1].map({n: i for i, n in enumerate(label_names)}).to_numpy()
    words = sp.csr_matrix(content.iloc[:, 1:-1].to_numpy(dtype=np.float64))

    idx = {pid: i for i, pid in enumerate(paper_ids)}
    cites = pd.read_csv(raw_dir / "cora.cites", sep="\t", header=None, names=["cited", "citing"])
    edges = np.array([[idx[c], idx[d]] for d, c in zip(cites["cited"], cites["citing"])], dtype=np.int64)
    edges = np.unique(edges, axis=0)
    return Cora(paper_ids, labels, label_names, words, edges)


def adjacency(n: int, edges: np.ndarray, undirected: bool = False) -> sp.csr_matrix:
    """A[i, j] = 1 if i -> j (citing -> cited). Undirected = symmetrised, binary."""
    a = sp.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    if undirected:
        a = a + a.T
    a.data[:] = 1.0
    a.eliminate_zeros()
    return a