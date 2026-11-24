"""Flip search: natural flips in the data, then realistic perturbations near the boundary."""

from __future__ import annotations

import base64
import hashlib
import io
import math
from datetime import UTC, datetime
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from picasso._util import derive_seed, read_json, write_model_json
from picasso.adapters import make_adapter
from picasso.audit import AuditResult
from picasso.data.loaders import DataSource, Item, Raw, open_source
from picasso.data.transforms import ParamValue, TransformChain
from picasso.engines.client import WorkerPool
from picasso.engines.envs import EnvironmentManager
from picasso.execution import Executor, Log, quiet
from picasso.flips.optimizers import make_optimizer
from picasso.model import load_model, model_inputs
from picasso.run import Run

FLIPS_FILE = "flips.json"
SearchMode = Literal["natural", "perturb"]


class NaturalFlip(BaseModel):
    key: str
    id: str
    label: str | None
    config_id: str
    ref_decision: str
    cand_decision: str
    margin: float | None  # None when the task has no decision boundary
    split: str


class PerturbationFlip(BaseModel):
    key: str
    id: str
    config_id: str
    reference: str
    transform_order: list[str]
    params: dict[str, dict[str, ParamValue]]
    noise_seed: int
    input_sha256: str
    ref_decision: str
    cand_decision: str
    disagreement: float
    start_margin: float | None
    evaluations: int
    thumbnail_png: str | None = None
    original_png: str | None = None


class SearchAttempt(BaseModel):
    key: str
    config_id: str
    found: bool
    evaluations: int
    best_disagreement: float


class FlipsResult(BaseModel):
    created: str
    reference: str
    seed: int
    natural: list[NaturalFlip] = Field(default_factory=list)
    nondeterministic: dict[str, list[str]] = Field(default_factory=dict)
    perturbation: list[PerturbationFlip] = Field(default_factory=list)
    attempts: list[SearchAttempt] = Field(default_factory=list)
    settings: dict[str, str] = Field(default_factory=dict)


def _finite(x: float) -> float | None:
    return x if math.isfinite(x) else None


def inputs_digest(inputs: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(inputs):
        arr = np.ascontiguousarray(inputs[name])
        h.update(name.encode())
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def thumbnail(raw: Raw, size: int = 96) -> str | None:
    if not isinstance(raw, Image.Image):
        return None
    img = raw.copy()
    img.thumbnail(
        (size, size), Image.Resampling.NEAREST if max(img.size) < size else Image.Resampling.LANCZOS
    )
    if max(img.size) < size:
        factor = max(1, size // max(img.size))
        img = img.resize((img.size[0] * factor, img.size[1] * factor), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def natural_flips(run: Run, audit: AuditResult) -> tuple[list[NaturalFlip], dict[str, list[str]]]:
    manifest = run.manifest
    adapter = make_adapter(manifest.task)
    samples = manifest.samples
    ref_outputs = run.load_outputs(manifest.reference)
    margins = [adapter.margin(r) for r in ref_outputs]
    flips: list[NaturalFlip] = []
    nondet: dict[str, list[str]] = {}
    for result in audit.ok():
        if result.nondeterminism is not None:
            keys = [s.key for s, f in zip(samples, result.nondeterminism.flips, strict=True) if f]
            if keys:
                nondet[result.config_id] = keys
        if result.config_id == manifest.reference or result.vs_reference is None:
            continue
        comp = result.vs_reference
        for i, flipped in enumerate(comp.flips):
            if not flipped:
                continue
            s = samples[i]
            flips.append(
                NaturalFlip(
                    key=s.key,
                    id=s.id,
                    label=s.label,
                    config_id=result.config_id,
                    ref_decision=comp.decisions_ref[i],
                    cand_decision=comp.decisions_cand[i],
                    margin=_finite(margins[i]),
                    split=s.split,
                )
            )
    flips.sort(key=lambda f: (f.margin if f.margin is not None else math.inf, f.config_id, f.key))
    return flips, nondet


class PerturbationSearch:
    def __init__(
        self,
        run: Run,
        executor: Executor,
        source: DataSource,
        transforms: list[str] | None,
        *,
        optimizer: str = "cmaes",
        log: Log = quiet,
    ) -> None:
        self.run = run
        self.executor = executor
        self.source = source
        self.chain = TransformChain(source, transforms)
        self.optimizer = optimizer
        self.adapter = make_adapter(run.manifest.task)
        self.reference = run.config(run.manifest.reference)
        self.log = log

    def item(self, key: str) -> Item:
        s = self.run.sample(key)
        return Item(id=s.id, label=s.label, source=s.source)

    def search(
        self, key: str, config_id: str, budget: int, start_margin: float
    ) -> tuple[PerturbationFlip | None, SearchAttempt]:
        seed = self.run.manifest.seed
        target = self.run.config(config_id)
        raw = self.source.load_raw(self.item(key))
        noise_seed = derive_seed(seed, "noise", key, config_id)
        rng = np.random.default_rng(derive_seed(seed, "optimizer", key, config_id))
        opt = make_optimizer(self.optimizer, self.chain.identity(), rng)
        evaluations = 0
        best = math.inf
        sample = self.run.sample(key)
        while evaluations < budget:
            asked = opt.ask()
            xs = asked[: budget - evaluations]
            params = [self.chain.decode(x) for x in xs]
            raws = [self.chain.apply(raw, p, noise_seed) for p in params]
            batch = [self.source.preprocess(r) for r in raws]
            ref_out = self.executor.run_arrays(self.reference, batch)
            cand_out = self.executor.run_arrays(target, batch)
            fs = [self.adapter.disagreement(r, c) for r, c in zip(ref_out, cand_out, strict=True)]
            evaluations += len(xs)
            best = min(best, *fs)
            hits = [i for i, f in enumerate(fs) if f <= 0.0]
            if hits:
                i = min(hits, key=lambda j: fs[j])
                flip = PerturbationFlip(
                    key=key,
                    id=sample.id,
                    config_id=config_id,
                    reference=self.reference.id,
                    transform_order=[t.name for t in self.chain.transforms],
                    params=params[i],
                    noise_seed=noise_seed,
                    input_sha256=inputs_digest(batch[i]),
                    ref_decision=self.adapter.decision(ref_out[i]),
                    cand_decision=self.adapter.decision(cand_out[i]),
                    disagreement=fs[i],
                    start_margin=_finite(start_margin),
                    evaluations=evaluations,
                    thumbnail_png=thumbnail(raws[i]),
                    original_png=thumbnail(raw),
                )
                return flip, SearchAttempt(
                    key=key,
                    config_id=config_id,
                    found=True,
                    evaluations=evaluations,
                    best_disagreement=fs[i],
                )
            if len(xs) == len(asked):
                # A population cut short by the budget is never fed back: CMA-ES assumes
                # full generations, and the loop ends right after it anyway.
                opt.tell(xs, fs)
        return None, SearchAttempt(
            key=key,
            config_id=config_id,
            found=False,
            evaluations=evaluations,
            best_disagreement=best,
        )


def find_flips(
    run: Run,
    audit: AuditResult,
    *,
    search: SearchMode = "perturb",
    budget: int = 200,
    starts: int = 5,
    transforms: list[str] | None = None,
    targets: list[str] | None = None,
    optimizer: str = "cmaes",
    envs: EnvironmentManager | None = None,
    log: Log = quiet,
) -> FlipsResult:
    manifest = run.manifest
    natural, nondet = natural_flips(run, audit)
    log(f"{len(natural)} natural flips across {len({f.config_id for f in natural})} configs")
    result = FlipsResult(
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        reference=manifest.reference,
        seed=manifest.seed,
        natural=natural,
        nondeterministic=nondet,
        settings={
            "search": search,
            "budget": str(budget),
            "starts": str(starts),
            "optimizer": optimizer,
        },
    )
    if search == "perturb":
        source = open_source(manifest.data, model_inputs(load_model(run.model_path)))
        ok_targets = [c.config_id for c in audit.ok() if c.config_id != manifest.reference]
        chosen = targets or ok_targets
        unknown = [t for t in chosen if t not in ok_targets]
        if unknown:
            raise ValueError(f"targets {unknown} have no successful audit results")
        adapter = make_adapter(manifest.task)
        ref_outputs = run.load_outputs(manifest.reference)
        margins = [adapter.margin(r) for r in ref_outputs]
        env = manifest.environment
        drivers = {k: env.driver_for(k) for k in ("cpu", "gpu", "npu")}
        with WorkerPool(run.scratch, envs, driver_versions=drivers) as pool:
            executor = Executor(run, pool, log)
            searcher = PerturbationSearch(
                run, executor, source, transforms, optimizer=optimizer, log=log
            )
            result.settings["transforms"] = ",".join(t.name for t in searcher.chain.transforms)
            if searcher.chain.dim == 0:
                log("no transform parameters apply to this data; skipping perturbation search")
                return _save(run, result)
            for config_id in chosen:
                comp = audit.result(config_id).vs_reference
                flipped = set() if comp is None else {i for i, f in enumerate(comp.flips) if f}
                order = sorted(
                    (i for i in range(len(manifest.samples)) if i not in flipped),
                    key=lambda i: (margins[i], i),
                )[:starts]
                for i in order:
                    key = manifest.samples[i].key
                    flip, attempt = searcher.search(key, config_id, budget, margins[i])
                    result.attempts.append(attempt)
                    if flip is not None:
                        result.perturbation.append(flip)
                        log(
                            f"flip on {config_id} near {flip.id} "
                            f"after {attempt.evaluations} evaluations"
                        )
        log(f"{len(result.perturbation)} perturbation flips from {len(result.attempts)} searches")
    return _save(run, result)


def _save(run: Run, result: FlipsResult) -> FlipsResult:
    write_model_json(run.path / FLIPS_FILE, result)
    return result


def load_flips(run: Run) -> FlipsResult:
    path = run.path / FLIPS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{run.path} has no flip results; run `picasso flips` first")
    return FlipsResult.model_validate(read_json(path))


def replay_flip(
    run: Run, flip: PerturbationFlip, executor: Executor
) -> tuple[dict[str, np.ndarray], str, str]:
    """Re-create a perturbation flip's input from its parameters and re-run both engines.

    Returns the input tensors and the reference and candidate decisions.
    """
    source = open_source(run.manifest.data, model_inputs(load_model(run.model_path)))
    chain = TransformChain(source, flip.transform_order)
    s = run.sample(flip.key)
    raw = source.load_raw(Item(id=s.id, label=s.label, source=s.source))
    inputs = source.preprocess(chain.apply(raw, flip.params, flip.noise_seed))
    adapter = make_adapter(run.manifest.task)
    ref = executor.run_arrays(run.config(flip.reference), [inputs])[0]
    cand = executor.run_arrays(run.config(flip.config_id), [inputs])[0]
    return inputs, adapter.decision(ref), adapter.decision(cand)
