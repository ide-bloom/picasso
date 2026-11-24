"""Regression: absolute and relative error, tolerance exceedance, per-bucket breakdown."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter, as_vector
from picasso.stats import RateCI

_TINY = 1e-12
_EPS = 1e-12


def tolerance_slack(ref: np.ndarray, cand: np.ndarray, atol: float, rtol: float) -> float:
    """min(atol + rtol*|ref| - |cand - ref|); negative means the tolerance is exceeded."""
    if ref.shape != cand.shape:
        return -float("inf")
    if ref.size == 0:
        return 1.0
    slack = float(np.min(atol + rtol * np.abs(ref) - np.abs(cand - ref)))
    if np.isnan(slack):
        return -float("inf")
    return slack if slack != 0.0 else _TINY


class RegressionAdapter(TaskAdapter):
    name = "regression"
    buckets = 4

    def values(self, out: Outputs) -> np.ndarray:
        return as_vector(self.output(out))

    def decision(self, out: Outputs) -> str:
        v = self.values(out)
        return f"{v[0]:.4g}" if v.size == 1 else f"mean {v.mean():.4g}"

    def margin(self, ref: Outputs) -> float:
        return float("inf")

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        return tolerance_slack(
            self.values(ref), self.values(cand), self.config.atol, self.config.rtol
        )

    def groups_for(self, ref: Sequence[Outputs], labels: Sequence[str | None]) -> list[str]:
        if any(lab is not None for lab in labels):
            return [lab if lab is not None else "unlabeled" for lab in labels]
        means = np.array([self.values(r).mean() for r in ref])
        if means.size == 0:
            return []
        edges = np.quantile(means, np.linspace(0, 1, self.buckets + 1))
        groups: list[str] = []
        for m in means:
            idx = int(np.clip(np.searchsorted(edges, m, side="right") - 1, 0, self.buckets - 1))
            groups.append(f"q{idx + 1} [{edges[idx]:.3g}, {edges[idx + 1]:.3g}]")
        return groups

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        abs_err: list[np.ndarray] = []
        rel_err: list[np.ndarray] = []
        for r, c in zip(ref, cand, strict=True):
            rv, cv = self.values(r), self.values(c)
            if rv.shape != cv.shape:
                continue
            a = np.abs(cv - rv)
            abs_err.append(a)
            rel_err.append(a / (np.abs(rv) + _EPS))
        if not abs_err:
            return {}, {}
        a_all, r_all = np.concatenate(abs_err), np.concatenate(rel_err)
        return {
            "mean_abs_error": float(a_all.mean()),
            "max_abs_error": float(a_all.max()),
            "mean_rel_error": float(r_all.mean()),
            "max_rel_error": float(r_all.max()),
        }, {}
