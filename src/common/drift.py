"""Population Stability Index (PSI) over quantile bins.

Used to compare an online prediction distribution against the training-time
reference. PSI < 0.1 = stable, 0.1-0.25 = moderate shift, > 0.25 = material drift.
"""
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class ReferenceDistribution:
    bin_edges: List[float]
    expected_pct: List[float]

    def to_dict(self) -> dict:
        return {"bin_edges": self.bin_edges, "expected_pct": self.expected_pct}

    @classmethod
    def from_dict(cls, d: dict) -> "ReferenceDistribution":
        return cls(bin_edges=list(d["bin_edges"]), expected_pct=list(d["expected_pct"]))


def build_reference(values: np.ndarray, n_bins: int = 10) -> ReferenceDistribution:
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(values, qs))
    # Force open ends so future out-of-range values still get bucketed.
    edges[0] = -np.inf
    edges[-1] = np.inf
    hist, _ = np.histogram(values, bins=edges)
    pct = hist.astype(float) / max(1, hist.sum())
    return ReferenceDistribution(bin_edges=edges.tolist(), expected_pct=pct.tolist())


def compute_psi(
    reference: ReferenceDistribution,
    actual: np.ndarray,
    eps: float = 1e-4,
) -> float:
    if actual.size == 0:
        return 0.0
    edges = np.array(reference.bin_edges, dtype=float)
    hist, _ = np.histogram(actual, bins=edges)
    a = hist.astype(float) / max(1, hist.sum())
    e = np.array(reference.expected_pct, dtype=float)
    a = np.clip(a, eps, None)
    e = np.clip(e, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
