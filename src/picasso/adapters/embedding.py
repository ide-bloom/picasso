"""Embeddings: cosine similarity and nearest-neighbor rank agreement across the dataset."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter, as_vector
from picasso.stats import RateCI, rate_ci

_EPS = 1e-12


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > _EPS else (1.0 if np.allclose(a, b) else 0.0)


def neighbor_ranks(matrix: np.ndarray) -> np.ndarray:
    """For each row, the other rows ordered by descending cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.maximum(norms, _EPS)
    sims = unit @ unit.T
    np.fill_diagonal(sims, -np.inf)
    return np.argsort(-sims, axis=1, kind="stable")[:, :-1]


class EmbeddingAdapter(TaskAdapter):
    name = "embedding"

    def vector(self, out: Outputs) -> np.ndarray:
        return as_vector(self.output(out))

    def decision(self, out: Outputs) -> str:
        return f"norm {np.linalg.norm(self.vector(out)):.4g}"

    def margin(self, ref: Outputs) -> float:
        return float("inf")

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        value = cosine(self.vector(ref), self.vector(cand)) - self.config.cosine_threshold
        return value if value != 0.0 else 1e-12

    def group(self, ref: Outputs, label: str | None) -> str:
        return label if label is not None else "all"

    def dataset_flips(self, ref: Sequence[Outputs], cand: Sequence[Outputs]) -> list[bool]:
        flips = [self.is_flip(r, c) for r, c in zip(ref, cand, strict=True)]
        if len(ref) >= 3:
            nn_ref = neighbor_ranks(np.stack([self.vector(r) for r in ref]))[:, 0]
            nn_cand = neighbor_ranks(np.stack([self.vector(c) for c in cand]))[:, 0]
            flips = [f or bool(a != b) for f, a, b in zip(flips, nn_ref, nn_cand, strict=True)]
        return flips

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        cos = np.array(
            [cosine(self.vector(r), self.vector(c)) for r, c in zip(ref, cand, strict=True)]
        )
        metrics = {"mean_cosine": float(cos.mean()), "min_cosine": float(cos.min())}
        rates: dict[str, RateCI] = {}
        n = len(ref)
        if n >= 3:
            ranks_r = neighbor_ranks(np.stack([self.vector(r) for r in ref]))
            ranks_c = neighbor_ranks(np.stack([self.vector(c) for c in cand]))
            k = min(self.config.neighbors, n - 1)
            overlap = [
                len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ranks_r, ranks_c, strict=True)
            ]
            metrics[f"neighbor_overlap_at_{k}"] = float(np.mean(overlap))
            rates["nn1_agreement"] = rate_ci(int(np.sum(ranks_r[:, 0] == ranks_c[:, 0])), n)
        return metrics, rates
