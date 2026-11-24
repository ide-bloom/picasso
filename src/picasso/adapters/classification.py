"""Classification: top-1 and top-k agreement, flip rate, probability margins."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter, as_vector, softmax
from picasso.stats import RateCI, rate_ci

_TINY = 1e-12


class ClassificationAdapter(TaskAdapter):
    name = "classification"

    def probs(self, out: Outputs) -> np.ndarray:
        v = as_vector(self.output(out))
        mode = self.config.softmax
        if mode == "always":
            return softmax(v)
        if mode == "never":
            return v
        # Softmax is monotonic, so guessing wrong here never changes a top-1 decision;
        # it only changes the scale of margins.
        looks_like_probs = bool(np.all(v >= 0) and np.all(v <= 1) and abs(v.sum() - 1) < 2e-2)
        return v if looks_like_probs else softmax(v)

    def _name(self, index: int) -> str:
        names = self.config.class_names
        return names[index] if names and index < len(names) else str(index)

    def decision(self, out: Outputs) -> str:
        return self._name(int(np.argmax(self.probs(out))))

    def margin(self, ref: Outputs) -> float:
        p = np.sort(self.probs(ref))[::-1]
        return float(p[0] - p[1]) if p.size > 1 else float("inf")

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        i = int(np.argmax(self.probs(ref)))
        c = self.probs(cand)
        others = np.delete(c, i)
        score = float(c[i] - others.max()) if others.size else 1.0
        if int(np.argmax(c)) != i:
            return min(score, 0.0)
        return max(score, _TINY)

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        k = self.config.top_k
        top1 = topk_set = top1_in_k = 0
        diffs: list[float] = []
        for r, c in zip(ref, cand, strict=True):
            pr, pc = self.probs(r), self.probs(c)
            kk = min(k, pr.size)
            tr, tc = np.argsort(-pr, kind="stable")[:kk], np.argsort(-pc, kind="stable")[:kk]
            top1 += int(tr[0] == tc[0])
            topk_set += int(set(tr.tolist()) == set(tc.tolist()))
            top1_in_k += int(tr[0] in tc)
            diffs.append(float(np.max(np.abs(pr - pc))))
        n = len(ref)
        rates = {
            "top1_agreement": rate_ci(top1, n),
            f"top{k}_set_agreement": rate_ci(topk_set, n),
            f"ref_top1_in_top{k}": rate_ci(top1_in_k, n),
        }
        metrics = {
            "mean_max_abs_prob_diff": float(np.mean(diffs)),
            "max_abs_prob_diff": float(np.max(diffs)),
        }
        return metrics, rates
