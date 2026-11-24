"""Repair: apply candidate fixes and verify them on held-out data."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from typing import Literal

import onnx
from pydantic import BaseModel, Field

from picasso._util import read_json, safe_name, write_model_json
from picasso.adapters import make_adapter
from picasso.audit import AuditResult
from picasso.bisect.localize import BisectResult, bisect, load_bisects
from picasso.engines.client import WorkerError, WorkerPool
from picasso.engines.envs import EnvironmentManager
from picasso.execution import Executor, Log, quiet
from picasso.repair.candidates import Candidate, generate_candidates
from picasso.run import Run
from picasso.stats import RateCI, fisher_greater, fisher_less
from picasso.variants.build import VariantError

REPAIR_DIR = "repair"
REPAIR_FILE = "repair.json"
_RECIPE_KINDS = {"exclude_nodes", "exclude_op_types", "calibration", "symmetry"}


class RepairError(RuntimeError):
    pass


class OtherConfigCheck(BaseModel):
    config_id: str
    before: RateCI
    after: RateCI
    p_worse: float
    broken: bool


class CandidateResult(BaseModel):
    candidate: Candidate
    status: Literal["verified", "failed"]
    error: str | None = None
    before: RateCI | None = None
    after: RateCI | None = None
    p_value: float | None = None
    relative_reduction: float | None = None
    other_configs: list[OtherConfigCheck] = Field(default_factory=list)
    latency_before_ms: float | None = None
    latency_after_ms: float | None = None
    latency_ratio: float | None = None
    accepted: bool = False
    reasons: list[str] = Field(default_factory=list)
    model_path: str | None = None


class RepairResult(BaseModel):
    created: str
    reference: str
    target: str
    evidence_sample: str | None
    holdout_samples: int
    alpha: float
    latency_budget: float
    candidates: list[CandidateResult]
    best: str | None = None
    best_model_path: str | None = None


def _pick_target(run: Run, audit: AuditResult) -> str:
    ref = run.manifest.reference
    flipping = [
        c
        for c in audit.ok()
        if c.config_id != ref and c.vs_reference is not None and c.vs_reference.flip_rate.k > 0
    ]
    if not flipping:
        raise RepairError("no config flips against the reference; nothing to repair")
    return max(
        flipping, key=lambda c: c.vs_reference.flip_rate.rate if c.vs_reference else 0
    ).config_id


def _evidence(run: Run, reference: str, target: str) -> BisectResult | None:
    matching = [
        b
        for b in load_bisects(run)
        if b.reference_config == reference and b.target_config == target
    ]
    return matching[-1] if matching else None


def repair(
    run: Run,
    audit: AuditResult,
    *,
    target: str | None = None,
    max_candidates: int = 8,
    alpha: float = 0.05,
    latency_budget: float = 1.5,
    benchmark_iterations: int = 20,
    envs: EnvironmentManager | None = None,
    log: Log = quiet,
) -> RepairResult:
    manifest = run.manifest
    reference = manifest.reference
    target_id = target or _pick_target(run, audit)
    target_cfg = run.config(target_id)
    if audit.result(target_id).status != "ok":
        raise RepairError(f"{target_id} has no successful audit result")

    evidence = _evidence(run, reference, target_id)
    if evidence is None:
        log(f"no bisection for {reference}:{target_id} yet; running it first")
        evidence = bisect(run, reference, target_id, audit=audit, envs=envs, log=log)

    holdout = run.samples("holdout") or run.samples()
    keys = [s.key for s in holdout]
    labels = [s.label for s in holdout]
    adapter = make_adapter(manifest.task)
    ref_out = run.load_outputs(reference, keys)
    before = adapter.compare(ref_out, run.load_outputs(target_id, keys), labels).flip_rate
    log(f"{target_id} flips on {before.k}/{before.n} held-out samples before repair")

    others = [
        run.config(c.config_id)
        for c in audit.ok()
        if c.config_id not in (reference, target_id) and c.precision == target_cfg.precision
    ]
    others_before = {
        o.id: adapter.compare(ref_out, run.load_outputs(o.id, keys), labels).flip_rate
        for o in others
    }

    model = onnx.load(str(run.model_path))
    candidates = generate_candidates(target_cfg, model, evidence, max_candidates=max_candidates)
    out_root = run.path / REPAIR_DIR
    variants_dir = out_root / "variants"
    results: list[CandidateResult] = []
    env = manifest.environment
    drivers = {k: env.driver_for(k) for k in ("cpu", "gpu", "npu")}

    with WorkerPool(run.scratch, envs, driver_versions=drivers) as pool:
        executor = Executor(run, pool, log)
        bench_input = run.load_inputs(keys[0])
        baseline_client, baseline_session = executor.session(target_cfg)
        base_latency = baseline_client.benchmark(
            baseline_session.session_id, bench_input, iterations=benchmark_iterations
        ).mean_ms
        inputs = [run.load_inputs(k) for k in keys]
        for cand in candidates:
            log(f"verify {cand.id}: {cand.description}")
            res = CandidateResult(
                candidate=cand, status="verified", before=before, latency_before_ms=base_latency
            )
            try:
                path = executor.variant(cand.config, variants_dir)
                outs = executor.run_arrays(cand.config, inputs, path)
                after = adapter.compare(ref_out, outs, labels).flip_rate
                res.after = after
                res.p_value = fisher_less(after.k, after.n, before.k, before.n)
                res.relative_reduction = (
                    (before.rate - after.rate) / before.rate if before.rate > 0 else None
                )
                client, loaded = executor.session(cand.config, path)
                res.latency_after_ms = client.benchmark(
                    loaded.session_id, bench_input, iterations=benchmark_iterations
                ).mean_ms
                res.latency_ratio = res.latency_after_ms / max(base_latency, 1e-9)
                if cand.kind in _RECIPE_KINDS:
                    for other in others:
                        patched = other.model_copy(update={"recipe": cand.config.recipe})
                        o_path = executor.variant(patched, variants_dir)
                        o_after = adapter.compare(
                            ref_out, executor.run_arrays(patched, inputs, o_path), labels
                        ).flip_rate
                        o_before = others_before[other.id]
                        p_worse = fisher_greater(o_after.k, o_after.n, o_before.k, o_before.n)
                        res.other_configs.append(
                            OtherConfigCheck(
                                config_id=other.id,
                                before=o_before,
                                after=o_after,
                                p_worse=p_worse,
                                broken=p_worse < alpha,
                            )
                        )
                dest = out_root / safe_name(cand.id)
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest / "model.onnx")
                write_model_json(dest / "recipe.json", cand)
                res.model_path = str(dest / "model.onnx")
            except (WorkerError, VariantError) as exc:
                res.status = "failed"
                res.error = str(exc)
                results.append(res)
                log(f"  failed: {exc}")
                continue
            res.accepted, res.reasons = _decide(res, alpha, latency_budget)
            log(
                f"  flips {res.after.k if res.after else '?'}/{before.n}, p={res.p_value:.3g}, "
                f"latency x{res.latency_ratio:.2f} -> {'accepted' if res.accepted else 'rejected'}"
            )
            results.append(res)

    accepted = [r for r in results if r.accepted and r.after is not None]
    best = min(
        accepted,
        key=lambda r: (r.after.rate if r.after else 1.0, r.latency_ratio or 1.0),
        default=None,
    )
    result = RepairResult(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        reference=reference,
        target=target_id,
        evidence_sample=evidence.sample_id if evidence else None,
        holdout_samples=len(keys),
        alpha=alpha,
        latency_budget=latency_budget,
        candidates=results,
    )
    if best is not None and best.model_path:
        best_dir = out_root / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best.model_path, best_dir / "model.onnx")
        write_model_json(best_dir / "recipe.json", best.candidate)
        result.best = best.candidate.id
        result.best_model_path = str(best_dir / "model.onnx")
    write_model_json(run.path / REPAIR_FILE, result)
    return result


def _decide(res: CandidateResult, alpha: float, latency_budget: float) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    before, after = res.before, res.after
    if before is None or after is None or res.p_value is None:
        return False, ["not measured"]
    if after.k >= before.k:
        reasons.append("flip rate did not decrease")
    elif res.p_value >= alpha:
        reasons.append(f"reduction not significant (p={res.p_value:.3g} >= {alpha})")
    broken = [o.config_id for o in res.other_configs if o.broken]
    if broken:
        reasons.append(f"worse agreement on {', '.join(broken)}")
    if res.latency_ratio is not None and res.latency_ratio > latency_budget:
        reasons.append(f"latency x{res.latency_ratio:.2f} exceeds budget x{latency_budget}")
    if not reasons:
        reasons.append(f"flips {before.k}->{after.k} of {after.n}, p={res.p_value:.3g}")
        return True, reasons
    return False, reasons


def load_repair(run: Run) -> RepairResult | None:
    path = run.path / REPAIR_FILE
    return RepairResult.model_validate(read_json(path)) if path.exists() else None
