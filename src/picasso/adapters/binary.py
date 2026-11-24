"""Binary or threshold decisions: crossing rate and distance to the threshold."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter, as_vector
from picasso.stats import RateCI

_TINY = 1e-12


class BinaryAdapter(TaskAdapter):
    name = "binary"

    def score(self, out: Outputs) -> float:
        v = as_vector(self.output(out))
        if v.size == 1:
            return float(v[0])
        if v.size == 2:
            # Two-way softmax output: the positive class is index 1.
            return float(v[1])
        raise ValueError(f"binary task expects 1 or 2 output values, got {v.size}")

    def decision(self, out: Outputs) -> str:
        return "positive" if self.score(out) >= self.config.threshold else "negative"

    def margin(self, ref: Outputs) -> float:
        return abs(self.score(ref) - self.config.threshold)

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        t = self.config.threshold
        ref_positive = self.score(ref) >= t
        c = self.score(cand)
        value = c - t if ref_positive else t - c
        if (c >= t) == ref_positive:
            return max(value, _TINY)
        return min(value, 0.0)

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        diffs = np.array(
            [abs(self.score(r) - self.score(c)) for r, c in zip(ref, cand, strict=True)]
        )
        return {
            "mean_abs_score_diff": float(diffs.mean()),
            "max_abs_score_diff": float(diffs.max()),
        }, {}
