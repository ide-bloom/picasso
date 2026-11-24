"""Command-line interface."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.table import Table

from picasso import __version__
from picasso.adapters import TASK_TYPES, TaskConfig
from picasso.data.config import DataConfig, DataKind
from picasso.engines.envs import EnvironmentManager
from picasso.engines.protocol import OPT_LEVELS, OptLevel
from picasso.engines.registry import ENGINES, EngineSpec, platform_supported
from picasso.variants.recipe import PRECISIONS, Precision

app = typer.Typer(
    name="picasso",
    help="Find where the same ONNX model decides differently on CPU, GPU and NPU.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console(stderr=True)
out = Console()


def _log(message: str) -> None:
    console.print(f"[dim]•[/dim] {message}", highlight=False)


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def _fail(message: str, code: int = 2) -> typer.Exit:
    console.print(f"[bold red]error:[/bold red] {message}", highlight=False)
    return typer.Exit(code)


def _version(value: bool) -> None:
    if value:
        out.print(f"picasso {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    """Cross-engine divergence testing for ONNX models."""


# ---- shared option types ----------------------------------------------------------------

DataOpt = Annotated[Path, typer.Option("--data", help="Data folder or file.", exists=True)]
TaskOpt = Annotated[str, typer.Option("--task", help=f"One of: {', '.join(TASK_TYPES)}.")]
EnginesOpt = Annotated[str, typer.Option("--engines", help="Comma-separated engines.")]
PrecisionsOpt = Annotated[
    str, typer.Option("--precisions", help="Comma-separated: fp32,fp16,int8.")
]
OptLevelsOpt = Annotated[
    str, typer.Option("--opt-levels", help="Graph optimization levels: disable,basic,extended,all.")
]
KindOpt = Annotated[str, typer.Option("--data-kind", help="auto, images, audio, numpy, tabular.")]
MaxSamplesOpt = Annotated[int, typer.Option("--max-samples", help="Sample cap.")]
SeedOpt = Annotated[int, typer.Option("--seed", help="Seed for sampling, splits and search.")]
HoldoutOpt = Annotated[float, typer.Option("--holdout", help="Held-out fraction for repair.")]
InputNameOpt = Annotated[str | None, typer.Option("--input-name", help="Model input to feed.")]
ImageSizeOpt = Annotated[str | None, typer.Option("--image-size", help="HxW, e.g. 224x224.")]
LayoutOpt = Annotated[str, typer.Option("--layout", help="auto, nchw or nhwc.")]
ChannelOpt = Annotated[str, typer.Option("--channel-order", help="rgb or bgr.")]
ScaleOpt = Annotated[float, typer.Option("--scale", help="Pixel scale before mean/std.")]
MeanOpt = Annotated[
    str | None, typer.Option("--mean", help="Per-channel mean, e.g. 0.485,0.456,0.406.")
]
StdOpt = Annotated[str | None, typer.Option("--std", help="Per-channel std.")]
RateOpt = Annotated[int, typer.Option("--sample-rate", help="Audio sample rate.")]
FeaturesOpt = Annotated[str | None, typer.Option("--features", help="Tabular feature columns.")]
LabelOpt = Annotated[str | None, typer.Option("--label-column", help="Tabular label column.")]
HookOpt = Annotated[
    str | None, typer.Option("--hook", help="Preprocessing hook: file.py:function.")
]
OutputOpt = Annotated[str | None, typer.Option("--output-name", help="Model output to judge.")]
TopKOpt = Annotated[int, typer.Option("--top-k", help="k for top-k agreement.")]
ThresholdOpt = Annotated[float, typer.Option("--threshold", help="Binary decision threshold.")]
AtolOpt = Annotated[float, typer.Option("--atol", help="Absolute tolerance.")]
RtolOpt = Annotated[float, typer.Option("--rtol", help="Relative tolerance.")]
ClassNamesOpt = Annotated[
    Path | None, typer.Option("--class-names", help="Text file with one class name per line.")
]
ProviderOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--provider-option",
        help="Provider option as engine:key=value (repeatable), e.g. openvino:device_type=GPU.",
    ),
]
RunsDirOpt = Annotated[Path, typer.Option("--runs-dir", help="Where run directories go.")]
NameOpt = Annotated[str | None, typer.Option("--name", help="Run directory name.")]
EnginesDirOpt = Annotated[
    Path | None, typer.Option("--engines-dir", help="Engine environments (default .engines).")
]


def _floats3(text: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if text is None:
        return default
    parts = [float(v) for v in _split(text)]
    if len(parts) == 1:
        parts *= 3
    if len(parts) != 3:
        raise _fail("--mean/--std take one or three values")
    return (parts[0], parts[1], parts[2])


def _data_config(
    data: Path,
    kind: str,
    max_samples: int,
    seed: int,
    holdout: float,
    input_name: str | None,
    image_size: str | None,
    layout: str,
    channel_order: str,
    scale: float,
    mean: str | None,
    std: str | None,
    sample_rate: int,
    features: str | None,
    label_column: str | None,
    hook: str | None,
) -> DataConfig:
    size: tuple[int, int] | None = None
    if image_size:
        h, _, w = image_size.lower().partition("x")
        size = (int(h), int(w or h))
    hook_value = None
    if hook:
        file_part, _, func = hook.rpartition(":")
        hook_value = f"{Path(file_part).resolve()}:{func}"
    try:
        return DataConfig.model_validate(
            {
                "path": data.resolve(),
                "kind": cast(DataKind, kind),
                "max_samples": max_samples,
                "seed": seed,
                "holdout_fraction": holdout,
                "input_name": input_name,
                "image_size": size,
                "layout": layout,
                "channel_order": channel_order,
                "scale": scale,
                "mean": _floats3(mean, (0.0, 0.0, 0.0)),
                "std": _floats3(std, (1.0, 1.0, 1.0)),
                "sample_rate": sample_rate,
                "feature_columns": _split(features) or None,
                "label_column": label_column,
                "hook": hook_value,
            }
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc


def _task_config(
    task: str,
    output_name: str | None,
    top_k: int,
    threshold: float,
    atol: float,
    rtol: float,
    class_names: Path | None,
) -> TaskConfig:
    if task not in TASK_TYPES:
        raise _fail(f"unknown task {task!r}; use one of {', '.join(TASK_TYPES)}")
    names = None
    if class_names is not None:
        names = [line.strip() for line in class_names.read_text(encoding="utf-8").splitlines()]
    return TaskConfig(
        task=task,
        output_name=output_name,
        top_k=top_k,
        threshold=threshold,
        atol=atol,
        rtol=rtol,
        class_names=names,
    )


def _check_list(values: list[str], allowed: tuple[str, ...] | list[str], what: str) -> None:
    bad = [v for v in values if v not in allowed]
    if bad:
        raise _fail(f"unknown {what}: {', '.join(bad)} (choose from {', '.join(allowed)})")


def _load_run(path: Path) -> object:
    from picasso.run import Run

    try:
        return Run.load(path)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc


def _provider_options(values: list[str]) -> dict[str, dict[str, str]]:
    """Parse repeated ``engine:key=value`` options."""
    result: dict[str, dict[str, str]] = {}
    for value in values:
        engine, sep, pair = value.partition(":")
        key, eq, setting = pair.partition("=")
        if not sep or not eq or not key:
            raise _fail(f"--provider-option must look like engine:key=value, got {value!r}")
        if engine not in ENGINES:
            raise _fail(f"--provider-option names unknown engine {engine!r}")
        result.setdefault(engine, {})[key] = setting
    return result


def _audit_impl(
    model: Path,
    data_cfg: DataConfig,
    task_cfg: TaskConfig,
    engines: list[str],
    precisions: list[str],
    opt_levels: list[str],
    reference: str,
    runs_dir: Path,
    name: str | None,
    nondeterminism: str,
    engines_dir: Path | None,
    provider_options: list[str] | None = None,
) -> tuple[object, object]:
    from picasso.audit import AuditError, execute_audit, plan_configs, prepare_run
    from picasso.data.loaders import DataError
    from picasso.engines.envs import EnvironmentManager

    _check_list(engines, list(ENGINES), "engines")
    _check_list(precisions, PRECISIONS, "precisions")
    _check_list(opt_levels, OPT_LEVELS, "optimization levels")
    try:
        configs = plan_configs(
            engines,
            cast(list[Precision], precisions),
            cast(list[OptLevel], opt_levels),
            reference,
            _provider_options(provider_options or []),
        )
        run = prepare_run(
            model,
            data_cfg,
            task_cfg,
            configs,
            reference=reference,
            runs_dir=runs_dir,
            name=name,
            log=_log,
        )
        audit = execute_audit(
            run,
            envs=EnvironmentManager(engines_dir),
            nondeterminism=nondeterminism,  # type: ignore[arg-type]
            log=_log,
        )
    except (AuditError, DataError, ValueError, KeyError) as exc:
        raise _fail(str(exc)) from exc
    return run, audit


def _fmt_param(key: str, value: float | int | str) -> str:
    return f"{key}={value}" if isinstance(value, str) else f"{key}={value:.3g}"


def _print_audit(audit: object) -> None:
    from picasso.audit import AuditResult

    assert isinstance(audit, AuditResult)
    table = Table(title=f"Agreement with {audit.reference} ({audit.n_samples} samples)")
    for col in ("config", "status", "flip rate", "95% CI", "flips", "repeat-run flips"):
        table.add_column(col)
    for c in audit.configs:
        comp = c.vs_reference
        nd = c.nondeterminism
        table.add_row(
            c.config_id,
            c.status if not c.error else f"{c.status}: {c.error[:60]}",
            f"{comp.flip_rate.percent:.2f}%" if comp else "–",
            f"{100 * comp.flip_rate.low:.2f}–{100 * comp.flip_rate.high:.2f}%" if comp else "–",
            f"{comp.flip_rate.k}/{comp.flip_rate.n}" if comp else "–",
            f"{nd.flip_rate.k}/{nd.flip_rate.n}" if nd else "–",
        )
    out.print(table)


# ---- commands ---------------------------------------------------------------------------


def _engine_status(spec: EngineSpec, envs: EnvironmentManager) -> tuple[str, str]:
    ok, reason = platform_supported(spec)
    if not ok:
        return "unsupported", reason
    if spec.kind == "winml":
        exe = envs.winml_worker()
        return ("ready", str(exe)) if exe else ("not built", "picasso engines --install winml")
    install_info = envs.installed(spec)
    if install_info:
        return "installed", f"{install_info.package} {install_info.version}"
    interp = envs.interpreter(spec)
    if interp is not None:
        return "host", f"uses {interp}"
    return "not installed", spec.install_hint or f"picasso engines --install {spec.name}"


@app.command()
def engines(
    install: Annotated[
        str | None, typer.Option("--install", help="Create or update an engine environment.")
    ] = None,
    version: Annotated[
        str | None, typer.Option("--version", help="Package version to install.")
    ] = None,
    winml_source: Annotated[
        Path, typer.Option("--winml-source", help="Windows ML worker source folder.")
    ] = Path("winml"),
    engines_dir: EnginesDirOpt = None,
) -> None:
    """Detect hardware and providers, list engines, and install engine environments."""
    from picasso.engines.envs import EngineEnvironmentError, EnvironmentManager
    from picasso.engines.registry import get_engine
    from picasso.environment import collect_environment

    envs = EnvironmentManager(engines_dir)
    if install:
        try:
            if install == "winml" or install.startswith("winml-"):
                exe = envs.install_winml(winml_source.resolve())
                out.print(f"Windows ML worker built at {exe}")
            else:
                done = envs.install(get_engine(install), version)
                where = envs.env_dir(get_engine(install))
                out.print(f"{done.engine}: {done.package} {done.version} at {where}")
        except (EngineEnvironmentError, KeyError) as exc:
            raise _fail(str(exc)) from exc
        return
    env = collect_environment()
    devices = Table(title="Devices")
    for col in ("kind", "name", "driver"):
        devices.add_column(col)
    for d in env.devices:
        devices.add_row(d.kind, d.name, d.driver_version or "–")
    out.print(devices)
    table = Table(title=f"Engines (environments in {envs.root})")
    for col in ("engine", "provider", "device", "status", "detail"):
        table.add_column(col)
    for spec in ENGINES.values():
        status, detail = _engine_status(spec, envs)
        table.add_row(spec.name, spec.provider, spec.device, status, detail)
    out.print(table)


@app.command()
def audit(
    model: Annotated[Path, typer.Argument(help="ONNX model.", exists=True, dir_okay=False)],
    data: DataOpt,
    task: TaskOpt,
    engines: EnginesOpt = "cpu",
    precisions: PrecisionsOpt = "fp32,fp16,int8",
    opt_levels: OptLevelsOpt = "all",
    reference: Annotated[str, typer.Option("--reference", help="Reference config.")] = "cpu-fp32",
    nondeterminism: Annotated[
        str, typer.Option("--nondeterminism", help="Repeat-run check: engine, all or off.")
    ] = "engine",
    data_kind: KindOpt = "auto",
    max_samples: MaxSamplesOpt = 500,
    seed: SeedOpt = 0,
    holdout: HoldoutOpt = 0.3,
    input_name: InputNameOpt = None,
    image_size: ImageSizeOpt = None,
    layout: LayoutOpt = "auto",
    channel_order: ChannelOpt = "rgb",
    scale: ScaleOpt = 1.0 / 255.0,
    mean: MeanOpt = None,
    std: StdOpt = None,
    sample_rate: RateOpt = 16000,
    features: FeaturesOpt = None,
    label_column: LabelOpt = None,
    hook: HookOpt = None,
    output_name: OutputOpt = None,
    top_k: TopKOpt = 5,
    threshold: ThresholdOpt = 0.5,
    atol: AtolOpt = 1e-3,
    rtol: RtolOpt = 1e-2,
    class_names: ClassNamesOpt = None,
    runs_dir: RunsDirOpt = Path("picasso-runs"),
    name: NameOpt = None,
    provider_option: ProviderOpt = None,
    engines_dir: EnginesDirOpt = None,
) -> None:
    """Run every engine and precision on the data and measure agreement."""
    if nondeterminism not in ("engine", "all", "off"):
        raise _fail("--nondeterminism must be engine, all or off")
    data_cfg = _data_config(
        data,
        data_kind,
        max_samples,
        seed,
        holdout,
        input_name,
        image_size,
        layout,
        channel_order,
        scale,
        mean,
        std,
        sample_rate,
        features,
        label_column,
        hook,
    )
    task_cfg = _task_config(task, output_name, top_k, threshold, atol, rtol, class_names)
    run, result = _audit_impl(
        model,
        data_cfg,
        task_cfg,
        _split(engines),
        _split(precisions),
        _split(opt_levels),
        reference,
        runs_dir,
        name,
        nondeterminism,
        engines_dir,
        provider_option,
    )
    _print_audit(result)
    out.print(f"run: {getattr(run, 'path', '')}")


@app.command()
def flips(
    run_dir: Annotated[Path, typer.Argument(help="Run directory.", exists=True, file_okay=False)],
    search: Annotated[str, typer.Option("--search", help="natural or perturb.")] = "perturb",
    budget: Annotated[int, typer.Option("--budget", help="Evaluations per search.")] = 200,
    starts: Annotated[int, typer.Option("--starts", help="Start points per target config.")] = 5,
    transforms: Annotated[
        str | None, typer.Option("--transforms", help="Comma-separated transform names.")
    ] = None,
    targets: Annotated[str | None, typer.Option("--targets", help="Configs to search.")] = None,
    optimizer: Annotated[str, typer.Option("--optimizer", help="cmaes or random.")] = "cmaes",
    engines_dir: EnginesDirOpt = None,
) -> None:
    """Mine natural flips, then search for realistic perturbation flips."""
    from picasso.audit import load_audit
    from picasso.engines.envs import EnvironmentManager
    from picasso.flips.search import find_flips
    from picasso.run import Run

    if search not in ("natural", "perturb"):
        raise _fail("--search must be natural or perturb")
    run = _load_run(run_dir)
    assert isinstance(run, Run)
    try:
        result = find_flips(
            run,
            load_audit(run),
            search=search,  # type: ignore[arg-type]
            budget=budget,
            starts=starts,
            transforms=_split(transforms) or None,
            targets=_split(targets) or None,
            optimizer=optimizer,
            envs=EnvironmentManager(engines_dir),
            log=_log,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise _fail(str(exc)) from exc
    table = Table(title="Flips")
    for col in ("kind", "sample", "config", "reference", "candidate", "detail"):
        table.add_column(col)
    for f in result.natural[:20]:
        margin = "–" if f.margin is None else f"{f.margin:.3g}"
        table.add_row(
            "natural", f.id, f.config_id, f.ref_decision, f.cand_decision, f"margin {margin}"
        )
    for p in result.perturbation:
        changed = ", ".join(
            f"{t}({', '.join(_fmt_param(k, v) for k, v in p.params[t].items())})"
            for t in p.transform_order
        )
        table.add_row("perturb", p.id, p.config_id, p.ref_decision, p.cand_decision, changed[:120])
    out.print(table)
    out.print(f"{len(result.natural)} natural, {len(result.perturbation)} perturbation flips")


@app.command()
def bisect(
    run_dir: Annotated[Path, typer.Argument(help="Run directory.", exists=True, file_okay=False)],
    pair: Annotated[
        str, typer.Option("--pair", help="<configA>:<configB>, e.g. cpu-fp32:cpu-int8.")
    ],
    input_id: Annotated[str | None, typer.Option("--input", help="Sample id or key.")] = None,
    threshold: Annotated[float, typer.Option("--threshold", help="Relative L2 threshold.")] = 0.01,
    max_nodes: Annotated[
        int, typer.Option("--max-nodes", help="Nodes evaluated standalone.")
    ] = 200,
    engines_dir: EnginesDirOpt = None,
) -> None:
    """Localize where two configs' outputs diverge inside the model."""
    from picasso.audit import load_audit
    from picasso.bisect.localize import BisectError, parse_pair
    from picasso.bisect.localize import bisect as run_bisect
    from picasso.engines.client import WorkerError
    from picasso.engines.envs import EnvironmentManager
    from picasso.run import Run

    run = _load_run(run_dir)
    assert isinstance(run, Run)
    try:
        a, b = parse_pair(pair)
        result = run_bisect(
            run,
            a,
            b,
            audit=load_audit(run),
            input_ref=input_id,
            threshold=threshold,
            max_nodes=max_nodes,
            envs=EnvironmentManager(engines_dir),
            log=_log,
        )
    except (BisectError, FileNotFoundError, ValueError, KeyError, WorkerError) as exc:
        raise _fail(str(exc)) from exc
    table = Table(title=f"{a} vs {b} on {result.sample_id}")
    for col in ("#", "node", "op", "accumulated", "local", "fused", "note"):
        table.add_column(col)
    for n in result.nodes:
        mark = " ◀" if n.node in result.top_contributors[:1] else ""
        table.add_row(
            str(n.index),
            n.node + mark,
            n.op_type,
            "–" if n.accumulated is None else f"{n.accumulated:.3g}",
            "–" if n.local is None else f"{n.local:.3g}",
            "–" if n.fused_region is None else f"#{n.fused_region}",
            (n.note or "")[:50],
        )
    out.print(table)
    out.print(f"first above {threshold}: {result.first_above_threshold or 'none'}")
    out.print(f"top local contributors: {', '.join(result.top_contributors) or 'none'}")


@app.command()
def repair(
    run_dir: Annotated[Path, typer.Argument(help="Run directory.", exists=True, file_okay=False)],
    max_candidates: Annotated[
        int, typer.Option("--max-candidates", help="Candidates to verify.")
    ] = 8,
    target: Annotated[str | None, typer.Option("--target", help="Config to repair.")] = None,
    alpha: Annotated[float, typer.Option("--alpha", help="Significance level.")] = 0.05,
    latency_budget: Annotated[
        float, typer.Option("--latency-budget", help="Max latency ratio vs. unrepaired.")
    ] = 1.5,
    engines_dir: EnginesDirOpt = None,
) -> None:
    """Generate, apply and verify fixes; write the patched model and the evidence."""
    from picasso.audit import load_audit
    from picasso.bisect.localize import BisectError
    from picasso.engines.envs import EnvironmentManager
    from picasso.repair.verify import RepairError
    from picasso.repair.verify import repair as run_repair
    from picasso.run import Run

    run = _load_run(run_dir)
    assert isinstance(run, Run)
    try:
        result = run_repair(
            run,
            load_audit(run),
            target=target,
            max_candidates=max_candidates,
            alpha=alpha,
            latency_budget=latency_budget,
            envs=EnvironmentManager(engines_dir),
            log=_log,
        )
    except (RepairError, BisectError, FileNotFoundError, KeyError) as exc:
        raise _fail(str(exc)) from exc
    table = Table(
        title=f"Repair candidates for {result.target} ({result.holdout_samples} held-out samples)"
    )
    for col in ("candidate", "flips", "p", "latency", "decision"):
        table.add_column(col)
    for r in result.candidates:
        flips_text = f"{r.before.k} → {r.after.k}" if r.before and r.after else "–"
        table.add_row(
            r.candidate.id,
            flips_text,
            "–" if r.p_value is None else f"{r.p_value:.3g}",
            "–" if r.latency_ratio is None else f"×{r.latency_ratio:.2f}",
            ("accepted" if r.accepted else ("failed" if r.status == "failed" else "rejected"))
            + f": {'; '.join(r.reasons) if r.reasons else (r.error or '')}"[:80],
        )
    out.print(table)
    if result.best:
        out.print(f"best: {result.best} -> {result.best_model_path}")
    else:
        out.print("no candidate was accepted")


@app.command()
def gate(
    model: Annotated[Path, typer.Argument(help="ONNX model.", exists=True, dir_okay=False)],
    data: DataOpt,
    task: TaskOpt,
    max_flip_rate: Annotated[
        str, typer.Option("--max-flip-rate", help="Limit in percent, e.g. 1 or 0.5%.")
    ],
    engines: EnginesOpt = "cpu",
    precisions: PrecisionsOpt = "fp32,fp16,int8",
    opt_levels: OptLevelsOpt = "all",
    reference: Annotated[str, typer.Option("--reference", help="Reference config.")] = "cpu-fp32",
    use_upper_bound: Annotated[
        bool, typer.Option("--use-upper-bound", help="Gate on the upper 95% Wilson bound.")
    ] = False,
    allow_missing: Annotated[
        bool, typer.Option("--allow-missing", help="Unavailable engines do not fail the gate.")
    ] = False,
    summary: Annotated[
        Path | None, typer.Option("--summary", help="Write the Markdown summary here.")
    ] = None,
    report: Annotated[
        bool, typer.Option("--report/--no-report", help="Build the HTML report.")
    ] = True,
    data_kind: KindOpt = "auto",
    max_samples: MaxSamplesOpt = 500,
    seed: SeedOpt = 0,
    input_name: InputNameOpt = None,
    image_size: ImageSizeOpt = None,
    layout: LayoutOpt = "auto",
    channel_order: ChannelOpt = "rgb",
    scale: ScaleOpt = 1.0 / 255.0,
    mean: MeanOpt = None,
    std: StdOpt = None,
    sample_rate: RateOpt = 16000,
    features: FeaturesOpt = None,
    label_column: LabelOpt = None,
    hook: HookOpt = None,
    output_name: OutputOpt = None,
    top_k: TopKOpt = 5,
    threshold: ThresholdOpt = 0.5,
    atol: AtolOpt = 1e-3,
    rtol: RtolOpt = 1e-2,
    runs_dir: RunsDirOpt = Path("picasso-runs"),
    name: NameOpt = None,
    provider_option: ProviderOpt = None,
    engines_dir: EnginesDirOpt = None,
) -> None:
    """CI mode: exit non-zero when any config's flip rate exceeds the limit."""
    from picasso.gate.gate import EXIT_ERROR, evaluate_gate, parse_rate, write_summary
    from picasso.report.html import build_report

    try:
        limit = parse_rate(max_flip_rate)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    data_cfg = _data_config(
        data,
        data_kind,
        max_samples,
        seed,
        0.3,
        input_name,
        image_size,
        layout,
        channel_order,
        scale,
        mean,
        std,
        sample_rate,
        features,
        label_column,
        hook,
    )
    task_cfg = _task_config(task, output_name, top_k, threshold, atol, rtol, None)
    try:
        run, result = _audit_impl(
            model,
            data_cfg,
            task_cfg,
            _split(engines),
            _split(precisions),
            _split(opt_levels),
            reference,
            runs_dir,
            name,
            "engine",
            engines_dir,
            provider_option,
        )
    except typer.Exit:
        raise typer.Exit(EXIT_ERROR) from None
    from picasso.audit import AuditResult
    from picasso.run import Run

    assert isinstance(run, Run) and isinstance(result, AuditResult)
    _print_audit(result)
    verdict = evaluate_gate(
        result,
        limit,
        run_dir=run.path,
        use_upper_bound=use_upper_bound,
        allow_missing=allow_missing,
    )
    if report:
        verdict.report_path = str(build_report(run))
    # Plain stdout: Rich would re-wrap the Markdown table and long paths.
    sys.stdout.write(write_summary(verdict, summary))
    sys.stdout.flush()
    raise typer.Exit(verdict.exit_code)


@app.command()
def report(
    run_dir: Annotated[Path, typer.Argument(help="Run directory.", exists=True, file_okay=False)],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="HTML file to write.")
    ] = None,
) -> None:
    """Build the self-contained HTML report (and report.json)."""
    from picasso.report.html import build_report
    from picasso.run import Run

    run = _load_run(run_dir)
    assert isinstance(run, Run)
    try:
        path = build_report(run, output)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    out.print(f"report: {path}")


@app.command()
def doctor(engines_dir: EnginesDirOpt = None) -> None:
    """Check Python, engines, drivers and Windows ML availability."""
    from picasso.engines.client import EngineUnavailableError, WorkerClient, worker_command
    from picasso.engines.envs import EnvironmentManager
    from picasso.engines.protocol import WorkerContext
    from picasso.engines.registry import platform_supported
    from picasso.environment import collect_environment

    env = collect_environment()
    envs = EnvironmentManager(engines_dir)
    table = Table(title="Picasso doctor")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")

    def row(check: str, ok: bool | None, detail: str) -> None:
        status = {
            True: "[green]ok[/green]",
            False: "[red]problem[/red]",
            None: "[yellow]info[/yellow]",
        }[ok]
        table.add_row(check, status, detail)

    row("picasso", True, __version__)
    row("python", sys.version_info >= (3, 12), f"{sys.version.split()[0]} ({sys.executable})")
    row(
        "os",
        True,
        f"{env.os} {env.os_display_version or ''} build {env.os_build or env.os_version} "
        f"({env.machine})",
    )
    row(
        "uv",
        shutil.which("uv") is not None,
        shutil.which("uv") or "not found; engines fall back to venv+pip",
    )
    for d in env.devices:
        row(
            f"device: {d.kind}",
            None,
            f"{d.name}" + (f" (driver {d.driver_version})" if d.driver_version else ""),
        )
    if sys.platform == "win32":
        try:
            build = int((env.os_build or "0").split(".")[0])
        except ValueError:
            build = 0
        row(
            "windows ml catalog",
            build >= 26100,
            "execution provider catalog needs Windows 11 24H2 (build 26100) or later"
            if build < 26100
            else "supported OS build",
        )
        row(
            "dotnet",
            shutil.which("dotnet") is not None,
            shutil.which("dotnet") or "needed only to build the Windows ML worker",
        )
    scratch = envs.root / "_doctor"
    for spec in ENGINES.values():
        ok, reason = platform_supported(spec)
        if not ok:
            row(f"engine: {spec.name}", None, reason)
            continue
        try:
            command = worker_command(spec, envs, scratch / spec.name / "stage")
        except EngineUnavailableError as exc:
            row(f"engine: {spec.name}", None, str(exc))
            continue
        context = WorkerContext(engine=spec.name, provider=spec.provider, device=spec.device)
        client = WorkerClient(command, context, scratch / spec.name, timeout=120)
        try:
            hello = client.start()
            if spec.kind == "winml":
                devices = ", ".join(f"{d.ep_name}/{d.device_type}" for d in hello.devices)
                row(
                    f"engine: {spec.name}",
                    True,
                    f"{hello.runtime} {hello.runtime_version}; devices: {devices}",
                )
            else:
                has = spec.provider in hello.available_providers
                row(
                    f"engine: {spec.name}",
                    has,
                    f"{hello.runtime} {hello.runtime_version}; "
                    f"providers: {', '.join(hello.available_providers)}",
                )
        except Exception as exc:  # noqa: BLE001 - doctor reports every failure as a row
            row(f"engine: {spec.name}", False, str(exc)[:200])
        finally:
            client.close()
    shutil.rmtree(scratch, ignore_errors=True)
    out.print(table)


def main() -> None:
    # Rich renders tables with box-drawing characters; make sure a legacy Windows console
    # code page does not turn them into an encoding error.
    if sys.platform == "win32":
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if reconfigure is not None:
                reconfigure(encoding="utf-8", errors="replace")
    app()


if __name__ == "__main__":
    main()
