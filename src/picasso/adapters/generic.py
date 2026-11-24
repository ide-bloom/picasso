"""Generic tensors: absolute/relative error and ULP distance."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter
from picasso.adapters.regression import tolerance_slack
from picasso.stats import RateCI

_EPS = 1e-12


def ulp_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of representable float32 values between a and b, elementwise.

    Both arrays are compared as float32 (FP16 outputs are widened first), mapping the IEEE
    bit patterns to a monotonic integer line so that -0.0 and +0.0 are 0 apart.
    """
    a32 = np.ascontiguousarray(a, dtype=np.float32)
    b32 = np.ascontiguousarray(b, dtype=np.float32)

    def ordered(x: np.ndarray) -> np.ndarray:
        i = x.view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)

    return np.asarray(np.abs(ordered(a32) - ordered(b32)))


class GenericAdapter(TaskAdapter):
    name = "generic"

    def tensors(self, out: Outputs) -> list[np.ndarray]:
        if self.config.output_name is not None:
            return [np.asarray(self.output(out))]
        return [np.asarray(v) for v in out.values()]

    def decision(self, out: Outputs) -> str:
        t = self.tensors(out)[0].astype(np.float64)
        return f"mean {t.mean():.4g}" if t.size else "empty"

    def margin(self, ref: Outputs) -> float:
        return float("inf")

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        slacks = [
            tolerance_slack(
                r.astype(np.float64), c.astype(np.float64), self.config.atol, self.config.rtol
            )
            for r, c in zip(self.tensors(ref), self.tensors(cand), strict=True)
        ]
        return min(slacks) if slacks else 1.0

    def group(self, ref: Outputs, label: str | None) -> str:
        return label if label is not None else "all"

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        max_abs: list[float] = []
        mean_abs: list[float] = []
        max_rel: list[float] = []
        max_ulp: list[float] = []
        for r_out, c_out in zip(ref, cand, strict=True):
            for r, c in zip(self.tensors(r_out), self.tensors(c_out), strict=True):
                if r.shape != c.shape or r.size == 0:
                    continue
                rf, cf = r.astype(np.float64), c.astype(np.float64)
                a = np.abs(cf - rf)
                max_abs.append(float(a.max()))
                mean_abs.append(float(a.mean()))
                max_rel.append(float((a / (np.abs(rf) + _EPS)).max()))
                if np.issubdtype(r.dtype, np.floating) and np.issubdtype(c.dtype, np.floating):
                    max_ulp.append(float(ulp_distance(r, c).max()))
        if not max_abs:
            return {}, {}
        metrics = {
            "max_abs_error": max(max_abs),
            "mean_abs_error": float(np.mean(mean_abs)),
            "max_rel_error": max(max_rel),
        }
        if max_ulp:
            metrics["max_ulp"] = max(max_ulp)
            metrics["median_max_ulp"] = float(np.median(max_ulp))
        return metrics, {}
