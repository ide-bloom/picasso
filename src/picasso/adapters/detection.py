"""Object detection: IoU+class box matching and mAP of the candidate against the reference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from picasso.adapters.base import Outputs, TaskAdapter
from picasso.stats import RateCI, rate_ci


@dataclass(frozen=True)
class Detections:
    boxes: np.ndarray  # [M, 4] x1, y1, x2, y2
    scores: np.ndarray  # [M]
    classes: np.ndarray  # [M] int

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    def filter(self, threshold: float) -> Detections:
        keep = self.scores >= threshold
        return Detections(self.boxes[keep], self.scores[keep], self.classes[keep])


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between [N,4] and [M,4] boxes."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


@dataclass(frozen=True)
class Matching:
    pairs: list[tuple[int, int, float]]
    unmatched_ref: list[int]
    unmatched_cand: list[int]


def match(ref: Detections, cand: Detections, iou_threshold: float) -> Matching:
    """Greedy matching in descending reference score order, same class only."""
    ious = iou(ref.boxes, cand.boxes)
    used: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    unmatched_ref: list[int] = []
    for i in np.argsort(-ref.scores, kind="stable"):
        best_j, best = -1, iou_threshold
        for j in range(len(cand)):
            if j in used or cand.classes[j] != ref.classes[i]:
                continue
            if ious[i, j] >= best:
                best_j, best = j, float(ious[i, j])
        if best_j >= 0:
            used.add(best_j)
            pairs.append((int(i), best_j, best))
        else:
            unmatched_ref.append(int(i))
    unmatched_cand = [j for j in range(len(cand)) if j not in used]
    return Matching(pairs, unmatched_ref, unmatched_cand)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP (the area under the monotone precision envelope)."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[0.0], precision, [0.0]])
    for i in range(p.size - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


class DetectionAdapter(TaskAdapter):
    name = "detection"

    def parse(self, out: Outputs) -> Detections:
        if self.config.output_name is not None or len(out) == 1:
            arr = np.asarray(self.output(out), dtype=np.float64)
            arr = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 1 else arr.reshape(0, 6)
            if arr.shape[-1] != 6:
                raise ValueError("detection output must be [N, 6]: x1, y1, x2, y2, score, class")
            return Detections(arr[:, :4], arr[:, 4], arr[:, 5].round().astype(np.int64))
        by_role: dict[str, np.ndarray] = {}
        for name, value in out.items():
            lower = name.lower()
            for role in ("box", "score", "class", "label"):
                if role in lower:
                    by_role["class" if role == "label" else role] = np.asarray(value)
        if not {"box", "score", "class"} <= set(by_role):
            raise ValueError("detection outputs need 'boxes', 'scores' and 'classes' tensors")
        boxes = by_role["box"].reshape(-1, 4).astype(np.float64)
        return Detections(
            boxes,
            by_role["score"].reshape(-1).astype(np.float64),
            by_role["class"].reshape(-1).round().astype(np.int64),
        )

    def kept(self, out: Outputs) -> Detections:
        return self.parse(out).filter(self.config.score_threshold)

    def decision(self, out: Outputs) -> str:
        d = self.kept(out)
        classes = sorted(int(c) for c in d.classes)
        return f"{len(d)} det" + (f" {classes}" if classes else "")

    def margin(self, ref: Outputs) -> float:
        scores = self.parse(ref).scores
        if scores.size == 0:
            return float("inf")
        return float(np.min(np.abs(scores - self.config.score_threshold)))

    def disagreement(self, ref: Outputs, cand: Outputs) -> float:
        r, c = self.kept(ref), self.kept(cand)
        m = match(r, c, self.config.iou_threshold)
        unmatched = len(m.unmatched_ref) + len(m.unmatched_cand)
        if unmatched:
            return -float(unmatched)
        slacks = [iou_value - self.config.iou_threshold for _, _, iou_value in m.pairs]
        slacks += [
            float(abs(s - self.config.score_threshold))
            for s in np.concatenate([r.scores, c.scores])
        ]
        return max(min(slacks), 1e-12) if slacks else 1.0

    def group(self, ref: Outputs, label: str | None) -> str:
        if label is not None:
            return label
        d = self.kept(ref)
        if len(d) == 0:
            return "no detections"
        values, counts = np.unique(d.classes, return_counts=True)
        return f"class {int(values[np.argmax(counts)])}"

    def dataset_metrics(
        self, ref: Sequence[Outputs], cand: Sequence[Outputs]
    ) -> tuple[dict[str, float], dict[str, RateCI]]:
        thr = self.config.iou_threshold
        refs = [self.kept(r) for r in ref]
        cands = [self.kept(c) for c in cand]
        total = unmatched = 0
        matched_ious: list[float] = []
        for r, c in zip(refs, cands, strict=True):
            m = match(r, c, thr)
            total += len(r) + len(c)
            unmatched += len(m.unmatched_ref) + len(m.unmatched_cand)
            matched_ious += [v for _, _, v in m.pairs]
        m_ap = self.map_vs_reference(refs, cands)
        metrics = {
            "map_vs_reference": m_ap,
            "map_difference": 1.0 - m_ap,
            "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 1.0,
        }
        rates = {"unmatched_box_rate": rate_ci(unmatched, total)} if total else {}
        return metrics, rates

    def map_vs_reference(self, refs: Sequence[Detections], cands: Sequence[Detections]) -> float:
        """mAP@iou_threshold of the candidate, treating the reference boxes as ground truth."""
        classes = sorted({int(c) for d in refs for c in d.classes})
        if not classes:
            return 1.0 if all(len(c) == 0 for c in cands) else 0.0
        aps: list[float] = []
        for cls in classes:
            npos = sum(int(np.sum(d.classes == cls)) for d in refs)
            records: list[tuple[float, int]] = []
            for r, c in zip(refs, cands, strict=True):
                gt = r.boxes[r.classes == cls]
                mask = c.classes == cls
                boxes, scores = c.boxes[mask], c.scores[mask]
                ious = iou(boxes, gt)
                taken: set[int] = set()
                for j in np.argsort(-scores, kind="stable"):
                    tp = 0
                    if gt.shape[0]:
                        k = int(np.argmax(ious[j]))
                        if ious[j, k] >= self.config.iou_threshold and k not in taken:
                            taken.add(k)
                            tp = 1
                    records.append((float(scores[j]), tp))
            if not records:
                aps.append(0.0)
                continue
            records.sort(key=lambda t: -t[0])
            tps = np.cumsum([t for _, t in records])
            fps = np.cumsum([1 - t for _, t in records])
            recall = tps / max(npos, 1)
            precision = tps / np.maximum(tps + fps, 1)
            aps.append(average_precision(recall, precision))
        return float(np.mean(aps))
