"""Bisection: localize where two configs' outputs diverge inside the model."""

from __future__ import annotations

import math
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnx
from pydantic import BaseModel, Field

from picasso._util import read_json, safe_name, write_model_json
from picasso.adapters import make_adapter
from picasso.audit import AuditResult
from picasso.bisect.graph import (
    Candidate,
    SubgraphExtractor,
    all_node_outputs,
    candidates,
    expose,
    np_dtype,
    observable_tensors,
    quant_params,
    tensor_types,
)
from picasso.engines.client import WorkerError, WorkerPool
from picasso.engines.envs import EnvironmentManager
from picasso.execution import Executor, Log, quiet
from picasso.run import ConfigSpec, Run

BISECT_DIR = "bisect"
_EPS = 1e-12


class NodeDivergence(BaseModel):
    index: int
    node: str
    op_type: str
    tensor: str
    target_tensor: str | None = None
    comparable: bool
    accumulated: float | None = None
    local: float | None = None
    max_abs: float | None = None
    cosine: float | None = None
    observable: bool | None = None
    fused_region: int | None = None
    note: str | None = None
    quant: dict[str, object] | None = None


class FusedRegion(BaseModel):
    id: int
    nodes: list[str]
    boundary_tensor: str | None


class BisectResult(BaseModel):
    created: str
    reference_config: str
    target_config: str
    sample_key: str
    sample_id: str
    threshold: float
    observability: str
    nodes: list[NodeDivergence]
    first_above_threshold: str | None
    top_contributors: list[str]
    fused_regions: list[FusedRegion] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def node(self, name: str) -> NodeDivergence:
        for n in self.nodes:
            if n.node == name:
                return n
        raise KeyError(name)


class BisectError(RuntimeError):
    pass


def rel_l2(ref: np.ndarray, cand: np.ndarray) -> float | None:
    """||cand - ref||_2 / max(||ref||_2, eps), computed in float64."""
    if ref.shape != cand.shape:
        return None
    a = ref.astype(np.float64).reshape(-1)
    b = cand.astype(np.float64).reshape(-1)
    value = float(np.linalg.norm(b - a) / max(float(np.linalg.norm(a)), _EPS))
    return value if math.isfinite(value) else None


def _cos(ref: np.ndarray, cand: np.ndarray) -> float | None:
    if ref.shape != cand.shape:
        return None
    a = ref.astype(np.float64).reshape(-1)
    b = cand.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom > _EPS else None


def parse_pair(pair: str) -> tuple[str, str]:
    if ":" not in pair:
        raise ValueError("--pair must look like <configA>:<configB>, e.g. cpu-fp32:cpu-int8")
    a, b = pair.split(":", 1)
    return a, b


def choose_input(run: Run, audit: AuditResult | None, ref_id: str, target_id: str) -> str:
    """The flipped sample with the smallest reference margin, else the most divergent one."""
    adapter = make_adapter(run.manifest.task)
    keys = [s.key for s in run.manifest.samples]
    ref_out = run.load_outputs(ref_id) if run.has_outputs(ref_id) else None
    cand_out = run.load_outputs(target_id) if run.has_outputs(target_id) else None
    if ref_out is None or cand_out is None:
        if audit is None:
            raise BisectError("no audit outputs for this pair; pass --input")
        raise BisectError(f"no outputs recorded for {ref_id} or {target_id}; pass --input")
    flips = adapter.dataset_flips(ref_out, cand_out)
    flipped = [i for i, f in enumerate(flips) if f]
    if flipped:
        best = min(flipped, key=lambda i: (adapter.margin(ref_out[i]), i))
        return keys[best]
    worst, worst_i = -1.0, 0
    for i, (r, c) in enumerate(zip(ref_out, cand_out, strict=True)):
        for name, value in r.items():
            if name in c and c[name].shape == value.shape and value.size:
                d = float(np.max(np.abs(value.astype(np.float64) - c[name].astype(np.float64))))
                if d > worst:
                    worst, worst_i = d, i
    return keys[worst_i]


def _feed(sub: onnx.ModelProto, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    feeds: dict[str, np.ndarray] = {}
    for inp in sub.graph.input:
        dtype = np_dtype(inp.type.tensor_type.elem_type)
        feeds[inp.name] = np.ascontiguousarray(values[inp.name]).astype(dtype)
    return feeds


def _select_nodes(nodes: list[Candidate], accumulated: dict[str, float], limit: int) -> set[str]:
    usable = [c for c in nodes if c.comparable]
    if len(usable) <= limit:
        return {c.node for c in usable}
    # Keep an even spread for the depth plot plus the nodes where error jumps the most.
    spread = {usable[int(i)].node for i in np.linspace(0, len(usable) - 1, limit // 2)}
    ranked = sorted(usable, key=lambda c: -accumulated.get(c.tensor, 0.0))
    for c in ranked:
        if len(spread) >= limit:
            break
        spread.add(c.node)
    return spread


def bisect(
    run: Run,
    reference_id: str,
    target_id: str,
    *,
    audit: AuditResult | None = None,
    input_ref: str | None = None,
    threshold: float = 0.01,
    max_nodes: int = 200,
    top: int = 5,
    envs: EnvironmentManager | None = None,
    log: Log = quiet,
) -> BisectResult:
    ref_cfg = run.config(reference_id)
    target_cfg = run.config(target_id)
    key = (
        run.sample(input_ref).key
        if input_ref
        else choose_input(run, audit, reference_id, target_id)
    )
    sample = run.sample(key)
    inputs = run.load_inputs(key)
    log(f"bisecting {reference_id} vs {target_id} on {sample.id}")
    work = run.scratch / "bisect" / f"{safe_name(reference_id)}__{safe_name(target_id)}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    warnings: list[str] = []
    env = run.manifest.environment
    drivers = {k: env.driver_for(k) for k in ("cpu", "gpu", "npu")}

    with WorkerPool(run.scratch, envs, driver_versions=drivers) as pool:
        executor = Executor(run, pool, log)
        ref_path = executor.variant(ref_cfg)
        target_path = executor.variant(target_cfg)
        ref_model = onnx.load(str(ref_path))
        target_model = onnx.load(str(target_path))
        cands = candidates(ref_model, target_model)
        if not cands:
            raise BisectError("the model has no floating-point intermediate tensors")

        ref_values = _run_exposed(
            executor,
            ref_cfg,
            ref_model,
            all_node_outputs(ref_model),
            work / "ref_exposed.onnx",
            inputs,
        )
        ref_values.update(inputs)
        comparable = [c.target_tensor for c in cands if c.target_tensor is not None]
        target_values = _run_exposed(
            executor, target_cfg, target_model, comparable, work / "target_exposed.onnx", inputs
        )

        observable = _observable(executor, target_cfg, target_path, work, warnings)

        accumulated: dict[str, float] = {}
        rows: dict[str, NodeDivergence] = {}
        for c in cands:
            row = NodeDivergence(
                index=c.index,
                node=c.node,
                op_type=c.op_type,
                tensor=c.tensor,
                target_tensor=c.target_tensor,
                comparable=c.comparable,
                note=c.note,
                observable=None
                if observable is None or c.target_tensor is None
                else c.target_tensor in observable,
                quant=quant_params(target_model, c.node),
            )
            tt = c.target_tensor
            if tt is not None and tt in target_values and c.tensor in ref_values:
                a, b = ref_values[c.tensor], target_values[tt]
                row.accumulated = rel_l2(a, b)
                row.cosine = _cos(a, b)
                if a.shape == b.shape and a.size:
                    row.max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                if row.accumulated is not None:
                    accumulated[c.tensor] = row.accumulated
            rows[c.node] = row

        selected = _select_nodes(cands, accumulated, max_nodes)
        ref_types = tensor_types(ref_model)
        fallback = {
            c.target_tensor: ref_types[c.tensor]
            for c in cands
            if c.target_tensor is not None and c.tensor in ref_types
        }
        fallback.update(
            {i: ref_types[i] for c in cands for i in c.activation_inputs if i in ref_types}
        )
        extractor = SubgraphExtractor(target_model, fallback)
        for c in cands:
            if c.node not in selected:
                continue
            row = rows[c.node]
            missing = [i for i in c.activation_inputs if i not in ref_values]
            if missing:
                row.note = f"inputs not observable in the reference: {missing}"
                continue
            if c.target_tensor is None:
                continue
            try:
                sub = extractor.extract(list(c.activation_inputs), [c.target_tensor])
            except Exception as exc:  # noqa: BLE001 - extraction limits are reported per node
                row.note = f"standalone extraction failed: {exc}"
                continue
            sub_path = work / f"node_{c.index:04d}.onnx"
            onnx.save(sub, str(sub_path))
            try:
                client, loaded = executor.session(target_cfg, sub_path, cache=False)
                try:
                    out = client.run_arrays(loaded.session_id, [_feed(sub, ref_values)])[0]
                finally:
                    executor.release(client, loaded)
            except WorkerError as exc:
                row.note = f"standalone run failed: {exc.message}"
                continue
            row.local = rel_l2(ref_values[c.tensor], out[c.target_tensor])

    nodes = [rows[c.node] for c in cands]
    regions = _fused_regions(nodes)
    first = next(
        (n.node for n in nodes if n.accumulated is not None and n.accumulated > threshold), None
    )
    ranked = sorted((n for n in nodes if n.local is not None), key=lambda n: -(n.local or 0.0))
    result = BisectResult(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        reference_config=reference_id,
        target_config=target_id,
        sample_key=key,
        sample_id=sample.id,
        threshold=threshold,
        observability="unknown" if observable is None else "known",
        nodes=nodes,
        first_above_threshold=first,
        top_contributors=[n.node for n in ranked[:top]],
        fused_regions=regions,
        warnings=warnings,
    )
    out_dir = run.path / BISECT_DIR
    write_model_json(
        out_dir / f"{safe_name(reference_id)}__{safe_name(target_id)}__{key}.json", result
    )
    return result


def _run_exposed(
    executor: Executor,
    config: ConfigSpec,
    model: onnx.ModelProto,
    names: list[str],
    path: Path,
    inputs: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    exposed = expose(model, names, tensor_types(model))
    onnx.save(exposed, str(path))
    client, loaded = executor.session(config, path, cache=False)
    try:
        return client.run_arrays(loaded.session_id, [inputs])[0]
    finally:
        executor.release(client, loaded)


def _observable(
    executor: Executor, config: ConfigSpec, model_path: Path, work: Path, warnings: list[str]
) -> set[str] | None:
    optimized = work / "target_optimized.onnx"
    try:
        client, loaded = executor.session(
            config, model_path, optimized_model_path=optimized, cache=False
        )
        warnings.extend(loaded.warnings)
        executor.release(client, loaded)
    except WorkerError as exc:
        warnings.append(f"could not inspect the optimized graph: {exc.message}")
        return None
    names = observable_tensors(optimized)
    if names is None:
        warnings.append(
            "the provider did not expose its optimized graph; fused regions are unknown"
        )
    return names


def _fused_regions(nodes: list[NodeDivergence]) -> list[FusedRegion]:
    """Group consecutive unobservable nodes; each group ends at the next observable tensor."""
    regions: list[FusedRegion] = []
    current: list[NodeDivergence] = []
    for node in nodes:
        if node.observable is None:
            # Nodes the target removed carry no observability information of their own.
            continue
        if node.observable is False:
            current.append(node)
            continue
        if current:
            region = FusedRegion(
                id=len(regions),
                nodes=[n.node for n in current],
                boundary_tensor=node.tensor if node.observable else None,
            )
            for n in current:
                n.fused_region = region.id
            regions.append(region)
            current = []
    if current:
        region = FusedRegion(id=len(regions), nodes=[n.node for n in current], boundary_tensor=None)
        for n in current:
            n.fused_region = region.id
        regions.append(region)
    return regions


def load_bisects(run: Run) -> list[BisectResult]:
    folder = run.path / BISECT_DIR
    if not folder.exists():
        return []
    return [
        BisectResult.model_validate(read_json(p))
        for p in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime)
    ]
