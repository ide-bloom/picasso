"""Flip search, bisection and repair on the synthetic scenarios (the definition of done)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from picasso.audit import AuditResult, load_audit, parse_config_id, plan_configs
from picasso.bisect.localize import bisect, load_bisects, parse_pair, rel_l2
from picasso.engines.client import WorkerPool
from picasso.execution import Executor
from picasso.flips.optimizers import CMAES, RandomSearch, make_optimizer
from picasso.flips.search import find_flips, inputs_digest, load_flips, replay_flip
from picasso.repair.verify import load_repair, repair
from picasso.run import Run


def test_audit_detects_the_planted_int8_flips(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    assert audit.result("cpu-fp32").status == "ok"
    int8 = audit.result("cpu-int8").vs_reference
    fp16 = audit.result("cpu-fp16").vs_reference
    assert int8 is not None and fp16 is not None
    assert int8.flip_rate.rate > 0.2
    assert fp16.flip_rate.rate < 0.05
    assert audit.agreement["cpu-fp32"]["cpu-int8"] == pytest.approx(1 - int8.flip_rate.rate)
    # The repeated-run check separates engine nondeterminism from divergence.
    nd = audit.result("cpu-fp32").nondeterminism
    assert nd is not None and nd.flip_rate.k == 0
    assert set(int8.per_group) == {"class0", "class1", "class2"}
    # Every result carries provenance, and the run records its environment.
    prov = audit.result("cpu-int8").provenance
    assert prov is not None and prov.precision == "int8" and prov.runtime_version
    assert run.manifest.environment.devices
    assert run.manifest.environment.engines["cpu"]["runtime"].startswith("onnxruntime")
    assert load_audit(run).reference == "cpu-fp32"


def test_samples_and_splits_are_recorded(planted: tuple[Run, AuditResult]) -> None:
    run, _ = planted
    holdout = run.samples("holdout")
    assert 0 < len(holdout) < len(run.samples())
    assert run.manifest.seed == 0


def test_config_ids() -> None:
    assert parse_config_id("cpu-int8") == ("cpu", "int8", "all")
    assert parse_config_id("winml-npu-fp16-optbasic") == ("winml-npu", "fp16", "basic")
    configs = plan_configs(["cpu"], ["fp32", "int8"], ["all", "disable"])
    assert [c.id for c in configs] == [
        "cpu-fp32",
        "cpu-fp32-optdisable",
        "cpu-int8",
        "cpu-int8-optdisable",
    ]
    with pytest.raises(ValueError, match="cannot parse"):
        parse_config_id("cpu")
    tuned = plan_configs(
        ["openvino"], ["fp32"], provider_options={"openvino": {"device_type": "GPU"}}
    )
    assert tuned[1].provider_options == {"device_type": "GPU"}
    assert tuned[0].provider_options == {}


def test_natural_flips_are_ranked_by_margin(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    result = find_flips(run, audit, search="natural")
    margins = [f.margin for f in result.natural if f.margin is not None]
    assert margins == sorted(margins)
    # FP16 can flip a few near-boundary samples where the CPU computes FP16 natively
    # (Arm64), so only the INT8 count is pinned.
    by_config = [f for f in result.natural if f.config_id == "cpu-int8"]
    assert len(by_config) == audit.result("cpu-int8").vs_reference.flip_rate.k  # type: ignore[union-attr]
    assert len(by_config) > len(result.natural) / 2
    assert load_flips(run).natural == result.natural


def test_perturbation_search_finds_reproducible_flips(
    small_margin: tuple[Run, AuditResult],
) -> None:
    run, audit = small_margin
    result = find_flips(run, audit, search="perturb", budget=80, starts=4, targets=["cpu-int8"])
    assert result.attempts
    assert result.perturbation, "expected at least one perturbation flip near the decision boundary"
    flipped_naturally = {f.key for f in result.natural}
    with WorkerPool(run.scratch) as pool:
        executor = Executor(run, pool)
        for flip in result.perturbation:
            assert flip.key not in flipped_naturally  # search starts from agreeing samples
            assert flip.ref_decision != flip.cand_decision
            assert flip.thumbnail_png and flip.original_png
            inputs, ref_decision, cand_decision = replay_flip(run, flip, executor)
            assert inputs_digest(inputs) == flip.input_sha256  # bit-identical input
            assert (ref_decision, cand_decision) == (flip.ref_decision, flip.cand_decision)


def test_random_search_optimizer(small_margin: tuple[Run, AuditResult]) -> None:
    run, audit = small_margin
    result = find_flips(
        run,
        audit,
        search="perturb",
        budget=16,
        starts=1,
        optimizer="random",
        transforms=["brightness", "contrast"],
        targets=["cpu-int8"],
    )
    assert result.settings["optimizer"] == "random"
    assert all(a.evaluations <= 16 for a in result.attempts)


def test_optimizers_minimize_a_quadratic() -> None:
    target = np.array([0.2, 0.8, 0.5])
    for name in ("cmaes", "random"):
        opt = make_optimizer(name, np.full(3, 0.5), np.random.default_rng(0))
        best = np.inf
        for _ in range(40):
            xs = opt.ask()
            fs = [float(np.sum((x - target) ** 2)) for x in xs]
            best = min(best, *fs)
            assert all(np.all((x >= 0) & (x <= 1)) for x in xs)
            opt.tell(xs, fs)
        assert best < (0.01 if name == "cmaes" else 0.05)
    assert isinstance(make_optimizer("cmaes", np.zeros(2), np.random.default_rng(0)), CMAES)
    assert isinstance(make_optimizer("random", np.zeros(2), np.random.default_rng(0)), RandomSearch)
    with pytest.raises(ValueError, match="unknown optimizer"):
        make_optimizer("adam", np.zeros(2), np.random.default_rng(0))


def test_bisection_localizes_the_planted_layer(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    result = bisect(run, "cpu-fp32", "cpu-int8", audit=audit)
    assert result.top_contributors[0] == "planted_conv"
    assert result.first_above_threshold == "planted_conv"
    node = result.node("planted_conv")
    assert node.local is not None and node.local > 0.05
    assert node.quant is not None and any(k.startswith("input:") for k in node.quant)
    # Operators the quantizer folded away are reported, not blamed.
    assert result.node("relu1").comparable is False
    # The CPU provider fuses QDQ groups into quantized kernels: reported as fused regions.
    assert result.observability == "known"
    assert result.fused_regions
    assert load_bisects(run)[-1].sample_key == result.sample_key


def test_bisection_with_explicit_input(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    sample = run.samples()[0]
    result = bisect(run, "cpu-fp32", "cpu-fp16", audit=audit, input_ref=sample.id)
    assert result.sample_id == sample.id
    assert all((n.local or 0.0) < 0.05 for n in result.nodes)


def test_repair_excludes_the_planted_layer(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    result = repair(run, audit, max_candidates=4, benchmark_iterations=5, latency_budget=10.0)
    assert result.target == "cpu-int8"
    by_id = {c.candidate.id: c for c in result.candidates}
    fix = by_id["exclude-planted_conv"]
    assert fix.accepted, fix.reasons
    assert fix.before is not None and fix.after is not None
    assert fix.after.rate < 0.5 * fix.before.rate
    assert fix.p_value is not None and fix.p_value < 0.05
    assert result.best is not None and result.best.startswith("exclude-")
    assert result.best_model_path and Path(result.best_model_path).exists()
    recipe = Path(result.best_model_path).with_name("recipe.json").read_text(encoding="utf-8")
    assert "planted_conv" in recipe
    assert load_repair(run) is not None


def test_rel_l2_and_pair_parsing() -> None:
    a = np.array([3.0, 4.0])
    assert rel_l2(a, a) == 0.0
    assert rel_l2(a, np.array([3.0, 5.0])) == pytest.approx(0.2)
    assert rel_l2(a, np.zeros(3)) is None
    assert parse_pair("cpu-fp32:dml-int8") == ("cpu-fp32", "dml-int8")
    with pytest.raises(ValueError, match="--pair"):
        parse_pair("cpu-fp32")
