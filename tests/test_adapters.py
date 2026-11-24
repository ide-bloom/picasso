from __future__ import annotations

import numpy as np
import pytest

from picasso.adapters import TaskConfig, make_adapter
from picasso.adapters.detection import Detections, average_precision, iou, match
from picasso.adapters.generic import ulp_distance


def out(values: list[float] | np.ndarray, name: str = "y") -> dict[str, np.ndarray]:
    return {name: np.asarray(values, dtype=np.float32)[None, ...]}


class TestClassification:
    adapter = make_adapter(TaskConfig(task="classification", top_k=2))

    def test_flips_and_agreement(self) -> None:
        ref = [out([3, 1, 0]), out([0, 2, 1]), out([1, 1.1, 0])]
        cand = [out([3, 1, 0]), out([0, 1, 2]), out([1.2, 1.1, 0])]
        comp = self.adapter.compare(ref, cand, ["a", "a", "b"])
        assert comp.flips == [False, True, True]
        assert comp.flip_rate.k == 2
        assert comp.rates["top1_agreement"].k == 1
        # top-2 sets: {0,1}={0,1}; {1,2}={2,1}; {1,0}={0,1}
        assert comp.rates["top2_set_agreement"].k == 3
        assert comp.rates["ref_top1_in_top2"].k == 3
        assert comp.per_group["a"].k == 1 and comp.per_group["b"].k == 1
        assert comp.decisions_ref == ["0", "1", "1"]

    def test_margin_uses_probabilities(self) -> None:
        probs = out([0.6, 0.3, 0.1])
        assert self.adapter.margin(probs) == pytest.approx(0.3)
        logits = out([2.0, 0.0])
        p = np.exp([2.0, 0.0]) / np.exp([2.0, 0.0]).sum()
        assert self.adapter.margin(logits) == pytest.approx(p[0] - p[1])

    def test_disagreement_sign(self) -> None:
        assert self.adapter.disagreement(out([2, 1]), out([2, 1.5])) > 0
        assert self.adapter.disagreement(out([2, 1]), out([1, 2])) <= 0

    def test_class_names(self) -> None:
        named = make_adapter(TaskConfig(task="classification", class_names=["cat", "dog"]))
        assert named.decision(out([0.1, 0.9])) == "dog"


class TestBinary:
    adapter = make_adapter(TaskConfig(task="binary", threshold=0.5))

    def test_crossing_rate(self) -> None:
        ref = [out([0.7]), out([0.4]), out([0.51])]
        cand = [out([0.6]), out([0.55]), out([0.49])]
        comp = self.adapter.compare(ref, cand)
        assert comp.flips == [False, True, True]
        assert comp.metrics["max_abs_score_diff"] == pytest.approx(0.15, abs=1e-6)

    def test_margin_and_two_way_softmax(self) -> None:
        assert self.adapter.margin(out([0.8])) == pytest.approx(0.3)
        assert self.adapter.decision(out([0.3, 0.7])) == "positive"
        assert self.adapter.disagreement(out([0.5]), out([0.5])) > 0
        with pytest.raises(ValueError, match="1 or 2"):
            self.adapter.decision(out([0.1, 0.2, 0.7]))


class TestRegression:
    adapter = make_adapter(TaskConfig(task="regression", atol=0.01, rtol=0.0))

    def test_errors_and_exceedance(self) -> None:
        ref = [out([1.0]), out([2.0]), out([3.0]), out([4.0])]
        cand = [out([1.005]), out([2.05]), out([3.0]), out([4.02])]
        comp = self.adapter.compare(ref, cand)
        assert comp.flips == [False, True, False, True]
        assert comp.metrics["max_abs_error"] == pytest.approx(0.05, abs=1e-5)
        assert comp.metrics["max_rel_error"] == pytest.approx(0.025, abs=1e-5)
        assert len(comp.per_group) == 4  # quartile buckets
        assert self.adapter.margin(ref[0]) == float("inf")


class TestDetection:
    adapter = make_adapter(TaskConfig(task="detection", iou_threshold=0.5, score_threshold=0.3))

    @staticmethod
    def det(rows: list[list[float]]) -> dict[str, np.ndarray]:
        return {"det": np.asarray(rows, dtype=np.float32).reshape(1, -1, 6)}

    def test_iou(self) -> None:
        a = np.array([[0, 0, 2, 2]], float)
        b = np.array([[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6]], float)
        np.testing.assert_allclose(iou(a, b), [[1 / 7, 1.0, 0.0]])

    def test_matching_requires_class_and_iou(self) -> None:
        ref = Detections(np.array([[0, 0, 1, 1.0]]), np.array([0.9]), np.array([1]))
        same = Detections(np.array([[0, 0, 1, 1.05]]), np.array([0.8]), np.array([1]))
        other_class = Detections(np.array([[0, 0, 1, 1.0]]), np.array([0.8]), np.array([2]))
        assert match(ref, same, 0.5).unmatched_ref == []
        assert match(ref, other_class, 0.5).unmatched_ref == [0]

    def test_compare_and_map(self) -> None:
        ref = [
            self.det([[0, 0, 1, 1, 0.9, 0], [2, 2, 3, 3, 0.8, 1]]),
            self.det([[0, 0, 1, 1, 0.9, 0]]),
        ]
        cand = [
            self.det([[0, 0, 1, 1, 0.85, 0], [2, 2, 3, 3, 0.75, 1]]),
            self.det([[0, 0, 1, 1, 0.2, 0]]),  # dropped below the score threshold
        ]
        comp = self.adapter.compare(ref, cand)
        assert comp.flips == [False, True]
        assert comp.metrics["map_vs_reference"] == pytest.approx(0.75)
        assert comp.metrics["map_difference"] == pytest.approx(0.25)
        assert comp.rates["unmatched_box_rate"].k == 1
        assert self.adapter.margin(ref[0]) == pytest.approx(0.5)

    def test_identical_outputs_have_perfect_map(self) -> None:
        ref = [self.det([[0, 0, 1, 1, 0.9, 0]])]
        comp = self.adapter.compare(ref, ref)
        assert comp.metrics["map_vs_reference"] == pytest.approx(1.0)
        assert comp.flip_rate.k == 0

    def test_ap_of_perfect_ranking(self) -> None:
        assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)

    def test_three_output_layout(self) -> None:
        separate = make_adapter(TaskConfig(task="detection"))
        outputs: dict[str, np.ndarray] = {
            "boxes": np.array([[[0, 0, 1, 1]]], np.float32),
            "scores": np.array([[0.9]], np.float32),
            "classes": np.array([[2]], np.int64),
        }
        assert separate.decision(outputs) == "1 det [2]"


class TestEmbedding:
    adapter = make_adapter(TaskConfig(task="embedding", cosine_threshold=0.99, neighbors=1))

    def test_cosine_and_neighbors(self) -> None:
        ref = [out([1, 0, 0]), out([0.9, 0.1, 0]), out([0, 1, 0]), out([0, 0.9, 0.2])]
        cand = [out([1, 0, 0]), out([0.9, 0.1, 0]), out([0, 1, 0]), out([0.9, 0.1, 0.0])]
        comp = self.adapter.compare(ref, cand)
        assert comp.flips[3] is True
        assert comp.flips[0] is False
        assert comp.metrics["min_cosine"] < 0.99
        assert comp.rates["nn1_agreement"].k < 4


class TestGeneric:
    adapter = make_adapter(TaskConfig(task="generic", atol=1e-6, rtol=0.0))

    def test_ulp_distance(self) -> None:
        one = np.float32(1.0)
        nxt = np.nextafter(one, np.float32(2.0))
        assert int(ulp_distance(np.array([one]), np.array([nxt]))[0]) == 1
        assert int(ulp_distance(np.array([0.0], np.float32), np.array([-0.0], np.float32))[0]) == 0
        neg = np.array([-1.0], np.float32)
        assert int(ulp_distance(neg, np.nextafter(neg, np.float32(0)))[0]) == 1

    def test_metrics(self) -> None:
        ref = [out([1.0, 2.0])]
        cand = [{"y": np.array([[1.0, 2.5]], np.float16)}]
        comp = self.adapter.compare(ref, cand)
        assert comp.flips == [True]
        assert comp.metrics["max_abs_error"] == pytest.approx(0.5)
        assert comp.metrics["max_rel_error"] == pytest.approx(0.25)
        assert comp.metrics["max_ulp"] > 0


def test_mismatched_lengths_are_rejected() -> None:
    adapter = make_adapter(TaskConfig(task="generic"))
    with pytest.raises(ValueError, match="samples"):
        adapter.compare([out([1.0])], [])


def test_missing_output_name() -> None:
    adapter = make_adapter(TaskConfig(task="generic", output_name="nope"))
    with pytest.raises(KeyError, match="nope"):
        adapter.decision(out([1.0]))
