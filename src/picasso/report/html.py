"""Self-contained offline HTML report and machine-readable JSON report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape
from markupsafe import Markup

from picasso import __version__
from picasso._util import write_text_atomic
from picasso.audit import AuditResult, load_audit
from picasso.bisect.localize import BisectResult, load_bisects
from picasso.flips.search import FlipsResult, load_flips
from picasso.repair.verify import RepairResult, load_repair
from picasso.report import plots
from picasso.run import Run

REPORT_HTML = "report.html"
REPORT_JSON = "report.json"


def _optional_flips(run: Run) -> FlipsResult | None:
    try:
        return load_flips(run)
    except FileNotFoundError:
        return None


def collect(
    run: Run,
) -> tuple[AuditResult, FlipsResult | None, list[BisectResult], RepairResult | None]:
    return load_audit(run), _optional_flips(run), load_bisects(run), load_repair(run)


def build_json(run: Run) -> dict[str, Any]:
    audit, flips, bisects, repair = collect(run)
    return {
        "picasso_version": __version__,
        "manifest": run.manifest.model_dump(mode="json"),
        "audit": audit.model_dump(mode="json"),
        "flips": flips.model_dump(mode="json") if flips else None,
        "bisect": [b.model_dump(mode="json") for b in bisects],
        "repair": repair.model_dump(mode="json") if repair else None,
    }


def build_report(run: Run, out: Path | None = None) -> Path:
    audit, flips, bisects, repair = collect(run)
    env = Environment(
        loader=PackageLoader("picasso.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda x: "–" if x is None else f"{100 * float(x):.2f}%"
    env.filters["num"] = lambda x: "–" if x is None else f"{float(x):.3g}"

    ok = audit.ok()
    heatmap = Markup(plots.agreement_heatmap(audit.agreement)) if len(audit.agreement) > 1 else None  # noqa: S704 - SVG we rendered ourselves
    group_charts = []
    for c in ok:
        if c.config_id == audit.reference or c.vs_reference is None:
            continue
        groups = {g: (r.rate, r.low, r.high) for g, r in c.vs_reference.per_group.items()}
        if groups:
            group_charts.append(
                {
                    "config": c.config_id,
                    "svg": Markup(plots.group_flip_rates(groups, c.config_id)),  # noqa: S704 - SVG we rendered ourselves
                    "rows": c.vs_reference.per_group,
                }
            )
    depth = [{"result": b, "svg": Markup(plots.divergence_depth(b))} for b in bisects]  # noqa: S704 - SVG we rendered ourselves
    samples = {s.key: s for s in run.manifest.samples}

    html = env.get_template("report.html.j2").render(
        version=__version__,
        run=run,
        manifest=run.manifest,
        audit=audit,
        ok=ok,
        heatmap=heatmap,
        group_charts=group_charts,
        flips=flips,
        bisects=depth,
        repair=repair,
        samples=samples,
    )
    target = out or run.path / REPORT_HTML
    write_text_atomic(target, html)
    write_text_atomic(run.path / REPORT_JSON, json.dumps(build_json(run), indent=2))
    return target
