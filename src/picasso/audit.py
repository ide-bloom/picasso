"""Audit: run every engine and precision on the data and measure agreement."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from picasso._util import read_json, write_model_json
from picasso.adapters import Comparison, TaskConfig, make_adapter
from picasso.data.config import DataConfig
from picasso.data.loaders import detect_kind, open_source
from picasso.data.sampling import sample_items, split_for
from picasso.engines.client import (
    EngineUnavailableError,
    WorkerError,
    WorkerPool,
)
from picasso.engines.envs import EnvironmentManager
from picasso.engines.protocol import OPT_LEVELS, OptLevel, Provenance
from picasso.engines.registry import get_engine
from picasso.environment import collect_environment
from picasso.execution import Executor, Log, quiet
from picasso.model import load_model, model_inputs
from picasso.run import ConfigSpec, Run, SampleRecord
from picasso.variants.build import VariantError
from picasso.variants.recipe import PRECISIONS, Precision, VariantRecipe

NondeterminismMode = Literal["engine", "all", "off"]
AUDIT_FILE = "audit.json"


class AuditError(RuntimeError):
    """The audit cannot produce a result (for example, the reference failed)."""


class ConfigResult(BaseModel):
    config_id: str
    engine: str
    precision: str
    opt_level: str
    status: Literal["ok", "failed", "skipped"]
    error: str | None = None
    provenance: Provenance | None = None
    latency_ms: float | None = None
    vs_reference: Comparison | None = None
    nondeterminism: Comparison | None = None
    nondeterminism_max_abs: float | None = None


class AuditResult(BaseModel):
    created: str
    reference: str
    seed: int
    n_samples: int
    configs: list[ConfigResult]
    agreement: dict[str, dict[str, float]] = Field(default_factory=dict)
    engines: dict[str, dict[str, str]] = Field(default_factory=dict)

    def result(self, config_id: str) -> ConfigResult:
        for c in self.configs:
            if c.config_id == config_id:
                return c
        raise KeyError(f"no result for {config_id!r}")

    def ok(self) -> list[ConfigResult]:
        return [c for c in self.configs if c.status == "ok"]


def parse_config_id(config_id: str) -> tuple[str, Precision, OptLevel]:
    parts = config_id.split("-")
    opt: OptLevel = "all"
    if parts[-1].startswith("opt") and parts[-1][3:] in OPT_LEVELS:
        opt = parts.pop()[3:]  # type: ignore[assignment]
    precision = parts.pop()
    if precision not in PRECISIONS:
        raise ValueError(f"cannot parse config id {config_id!r} (expected <engine>-<precision>)")
    return "-".join(parts), precision, opt


def make_config(engine: str, precision: Precision, opt_level: OptLevel = "all") -> ConfigSpec:
    get_engine(engine)
    return ConfigSpec(
        id=ConfigSpec.make_id(engine, precision, opt_level),
        engine=engine,
        precision=precision,
        opt_level=opt_level,
        recipe=VariantRecipe(precision=precision).normalized(),
    )


def plan_configs(
    engines: Sequence[str],
    precisions: Sequence[Precision],
    opt_levels: Sequence[OptLevel] = ("all",),
    reference: str = "cpu-fp32",
    provider_options: dict[str, dict[str, str]] | None = None,
) -> list[ConfigSpec]:
    """Every engine x precision x optimization level, reference first.

    ``provider_options`` maps an engine name to options merged over the engine defaults.
    """
    options = provider_options or {}
    ref_engine, ref_precision, ref_opt = parse_config_id(reference)
    configs = [make_config(ref_engine, ref_precision, ref_opt)]
    for engine in engines:
        for precision in precisions:
            for opt in opt_levels:
                cfg = make_config(engine, precision, opt)
                if all(c.id != cfg.id for c in configs):
                    configs.append(cfg)
    for cfg in configs:
        cfg.provider_options = dict(options.get(cfg.engine, {}))
    return configs


def prepare_run(
    model: Path,
    data: DataConfig,
    task: TaskConfig,
    configs: list[ConfigSpec],
    *,
    reference: str,
    runs_dir: Path,
    name: str | None = None,
    log: Log = quiet,
) -> Run:
    """Sample the data deterministically, preprocess it and create the run directory."""
    onnx_model = load_model(model)
    source = open_source(data, model_inputs(onnx_model))
    items = sample_items(source.items(), data.max_samples, data.seed)
    if not items:
        raise AuditError(f"no samples found under {data.path}")
    records = [
        SampleRecord(
            key=f"s{i:05d}",
            id=item.id,
            label=item.label,
            split=split_for(item.id, data.seed, data.holdout_fraction),
            source=item.source,
        )
        for i, item in enumerate(items)
    ]
    run = Run.create(
        runs_dir,
        model,
        {
            "task": task,
            "data": data,
            "data_kind": detect_kind(data),
            "seed": data.seed,
            "reference": reference,
            "configs": configs,
            "samples": records,
            "environment": collect_environment(),
        },
        name=name,
    )
    log(f"run directory: {run.path}")
    for item, record in zip(items, records, strict=True):
        run.save_inputs(record.key, source.load(item))
    log(f"prepared {len(records)} samples ({sum(r.split == 'holdout' for r in records)} held out)")
    return run


def _max_abs(a: Sequence[dict[str, np.ndarray]], b: Sequence[dict[str, np.ndarray]]) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        for name, value in x.items():
            other = y.get(name)
            if other is None or other.shape != value.shape or value.size == 0:
                continue
            diff = np.abs(value.astype(np.float64) - other.astype(np.float64))
            worst = max(worst, float(np.nanmax(diff)))
    return worst


def execute_audit(
    run: Run,
    *,
    envs: EnvironmentManager | None = None,
    nondeterminism: NondeterminismMode = "engine",
    timeout: float = 600.0,
    log: Log = quiet,
) -> AuditResult:
    manifest = run.manifest
    env = manifest.environment
    drivers = {kind: env.driver_for(kind) for kind in ("cpu", "gpu", "npu")}
    keys = [s.key for s in manifest.samples]
    labels = [s.label for s in manifest.samples]
    adapter = make_adapter(manifest.task)
    results: dict[str, ConfigResult] = {}
    engines_info: dict[str, dict[str, str]] = {}
    checked_engines: set[str] = set()

    ordered = sorted(manifest.configs, key=lambda c: c.id != manifest.reference)
    with WorkerPool(run.scratch, envs, driver_versions=drivers, timeout=timeout) as pool:
        executor = Executor(run, pool, log)
        for config in ordered:
            base: dict[str, Any] = {
                "config_id": config.id,
                "engine": config.engine,
                "precision": config.precision,
                "opt_level": config.opt_level,
            }
            try:
                client = pool.get(get_engine(config.engine))
            except EngineUnavailableError as exc:
                log(f"skip {config.id}: {exc}")
                results[config.id] = ConfigResult(status="skipped", error=str(exc), **base)
                continue
            except WorkerError as exc:
                log(f"fail {config.id}: {exc}")
                results[config.id] = ConfigResult(status="failed", error=str(exc), **base)
                continue
            hello = client.hello_result
            if hello is not None and config.engine not in engines_info:
                engines_info[config.engine] = {
                    "worker": hello.worker,
                    "runtime": f"{hello.runtime} {hello.runtime_version}",
                    "host": hello.host_version,
                    "available_providers": ", ".join(hello.available_providers),
                }
            try:
                log(f"run {config.id} on {len(keys)} samples")
                provenance, latency = executor.run_dataset(config, keys)
                result = ConfigResult(
                    status="ok", provenance=provenance, latency_ms=latency, **base
                )
                repeat = nondeterminism == "all" or (
                    nondeterminism == "engine" and config.engine not in checked_engines
                )
                if repeat:
                    checked_engines.add(config.engine)
                    executor.run_dataset(config, keys, repeat=1)
                    first = run.load_outputs(config.id)
                    second = run.load_outputs(config.id, repeat=1)
                    result.nondeterminism = adapter.compare(first, second, labels)
                    result.nondeterminism_max_abs = _max_abs(first, second)
                results[config.id] = result
            except (WorkerError, VariantError) as exc:
                log(f"fail {config.id}: {exc}")
                results[config.id] = ConfigResult(status="failed", error=str(exc), **base)

    reference = results.get(manifest.reference)
    if reference is None or reference.status != "ok":
        reason = reference.error if reference else "not run"
        raise AuditError(f"reference {manifest.reference} did not run: {reason}")

    ok_ids = [c.id for c in manifest.configs if results[c.id].status == "ok"]
    outputs = {cid: run.load_outputs(cid) for cid in ok_ids}
    ref_outputs = outputs[manifest.reference]
    for cid in ok_ids:
        results[cid].vs_reference = adapter.compare(ref_outputs, outputs[cid], labels)
    agreement: dict[str, dict[str, float]] = {}
    for a in ok_ids:
        agreement[a] = {}
        for b in ok_ids:
            if a == b:
                agreement[a][b] = 1.0
            elif b in agreement and a in agreement[b]:
                agreement[a][b] = agreement[b][a]
            else:
                agreement[a][b] = adapter.compare(outputs[a], outputs[b], labels).agreement

    env.engines = engines_info
    run.save()
    audit = AuditResult(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        reference=manifest.reference,
        seed=manifest.seed,
        n_samples=len(keys),
        configs=[results[c.id] for c in manifest.configs],
        agreement=agreement,
        engines=engines_info,
    )
    write_model_json(run.path / AUDIT_FILE, audit)
    return audit


def load_audit(run: Run) -> AuditResult:
    path = run.path / AUDIT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{run.path} has no audit results; run `picasso audit` first")
    return AuditResult.model_validate(read_json(path))
