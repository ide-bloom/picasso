"""Task adapter interface: how outputs become decisions, flips and metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from picasso.stats import RateCI, rate_ci

Outputs = dict[str, np.ndarray]

TaskType = Literal["classification", "binary", "regression", "detection", "embedding", "generic"]
TASK_TYPES: tuple[TaskType, ...] = (
    "classification",
    "binary",
    "regression",
    "detection",
    "embedding",
    "generic",
)


class TaskConfig(BaseModel):
    task: TaskType
    output_name: str | None = None
    # classification
    top_k: int = Field(default=5, ge=1)
    softmax: Literal["auto", "always", "never"] = "auto"
    class_names: list[str] | None = None
    # binary
    threshold: float = 0.5
    # regression / generic tolerance: |cand - ref| <= atol + rtol * |ref|
    atol: float = 1e-3
    rtol: float = 1e-2
    # detection
    iou_threshold: float = 0.5
    score_threshold: float = 0.25
    # embedding
    cosine_threshold: float = 0.99
    neighbors: int = Field(default=5, ge=1)


class Comparison(BaseModel):
    """Candidate outputs compared with reference outputs over a set of samples."""

    n: int
    flips: list[bool]
    flip_rate: RateCI
    metrics: dict[str, float] = Field(default_factory=dict)
    rates: dict[str, RateCI] = Field(default_factory=dict)
    groups: list[str] = Field(default_factory=list)
    per_group: dict[str, RateCI] = Field(default_factory=dict)
    decisions_ref: list[str] = Field(default_factory=list)
    decisions_cand: list[str] = Field(default_factory=list)

    @property
    def agreement(self) -> float:
        return 1.0 - self.flip_rate.rate


class TaskAdapter(ABC):
    name: TaskType

    def __init__(self, config: TaskConfig) -> None:
        self.config = config

    def output(self, out: Outputs) -> np.ndarray:
        if self.config.output_name is not None:
            try:
                return np.asarray(out[self.config.output_name])
            except KeyError:
                raise KeyError(
                    f"output {self.config.output_name!r} not found (have {sorted(out)})"
                ) from None
        return np.asarray(next(iter(out.values())))

    @abstractmethod
    def decision(self, out: Outputs) -> str:
        """A short human-readable decision for reports."""

    @abstractmethod
    def margin(self, ref: Outputs) -> float:
        """Distance from the reference output to its decision boundary (inf if none)."""

    @abstractmethod
    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        """A continuous score that is <= 0 exactly when the pair is a flip.

        Perturbation search minimizes it, so it should shrink smoothly as the candidate
        approaches a different decision than the reference.
        """

    def is_flip(self, ref: Outputs, cand: Outputs) -> bool:
        return self.disagreement(ref, cand) <= 0.0

    def group(self, ref: Outputs, label: str | None) -> str:
        return label if label is not None else self.decision(ref)

    def groups_for(self, ref: Sequence[Outputs], labels: Sequence[str | None]) -> list[str]:
        return [self.group(r, lab) for r, lab in zip(ref, labels, strict=True)]

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        return {}, {}

    def dataset_flips(self, ref: Sequence[Outputs], cand: Sequence[Outputs]) -> list[bool]:
        return [self.is_flip(r, c) for r, c in zip(ref, cand, strict=True)]

    def compare(
        self,
        ref: Sequence[Outputs],
        cand: Sequence[Outputs],
        labels: Sequence[str | None] | None = None,
    ) -> Comparison:
        if len(ref) != len(cand):
            raise ValueError(f"reference has {len(ref)} samples, candidate {len(cand)}")
        n = len(ref)
        labels = list(labels) if labels is not None else [None] * n
        if len(labels) != n:
            raise ValueError("labels must have one entry per sample")
        flips = self.dataset_flips(ref, cand)
        groups = self.groups_for(ref, labels)
        by_group: dict[str, list[bool]] = defaultdict(list)
        for g, f in zip(groups, flips, strict=True):
            by_group[g].append(f)
        metrics, rates = self.dataset_metrics(ref, cand) if n else ({}, {})
        return Comparison(
            n=n,
            flips=flips,
            flip_rate=rate_ci(sum(flips), n),
            metrics=metrics,
            rates=rates,
            groups=groups,
            per_group={g: rate_ci(sum(v), len(v)) for g, v in sorted(by_group.items())},
            decisions_ref=[self.decision(r) for r in ref],
            decisions_cand=[self.decision(c) for c in cand],
        )


def as_vector(arr: np.ndarray) -> np.ndarray:
    """Flatten a single-sample output (batch dimension of 1) to float64."""
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return np.asarray(e / e.sum())
