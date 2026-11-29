from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


@dataclass
class Cora:
    paper_ids: np.ndarray
    labels: np.ndarray
    label_names: list
    words: sp.csr_matrix
    edges: np.ndarray  # (E, 2) int64, each row = (citing, cited) node index

    @property
    def n(self) -> int:
        return len(self.paper_ids)


def load_cora(raw_dir=RAW_DIR) -> Cora:
    raw_dir = Path(raw_dir)
    content = pd.read_csv(raw_dir / "cora.content", sep="\t", header=None)
    paper_ids = content[0].to_numpy()
    label_names = sorted(content.iloc[:, -1].unique())
    labels = content.iloc[:, -1].map({name: i for i, name in enumerate(label_names)}).to_numpy()
    words = sp.csr_matrix(content.iloc[:, 1:-1].to_numpy(dtype=np.float64))

    idx = {pid: i for i, pid in enumerate(paper_ids)}
    # cora.cites line format (Cora README): <ID of cited paper> <ID of citing paper>
    # We store edges as citing -> cited, so the two columns are swapped here.
    cites = pd.read_csv(raw_dir / "cora.cites", sep="\t", header=None, names=["cited", "citing"])
    edges = np.array([[idx[s], idx[d]] for s, d in zip(cites["citing"], cites["cited"])], dtype=np.int64)
    return Cora(paper_ids, labels, label_names, words, edges)


def adjacency(n: int, edges: np.ndarray) -> sp.csr_matrix:
    """Directed adjacency matrix A[i, j] = 1 if i -> j."""
    return sp.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))