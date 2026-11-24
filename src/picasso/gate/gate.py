"""CI gate: audit, compare each config's flip rate with a limit, and summarize in Markdown."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from picasso._util import write_model_json
from picasso.audit import AuditResult

EXIT_PASS = 0
EXIT_VIOLATION = 1
EXIT_ERROR = 2


class GateRow(BaseModel):
    config_id: str
    status: Literal["pass", "fail", "skipped", "error"]
    flip_rate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    flips: int | None = None
    n: int | None = None
    detail: str | None = None


class GateResult(BaseModel):
    max_flip_rate: float  # a fraction, e.g. 0.01 for 1 %
    use_upper_bound: bool
    reference: str
    rows: list[GateRow] = Field(default_factory=list)
    exit_code: int
    run_dir: str
    report_path: str | None = None


def parse_rate(text: str) -> float:
    """'1.5', '1.5%' -> 0.015. Values are percentages, as on the command line."""
    value = float(text.strip().rstrip("%"))
    if not 0.0 <= value <= 100.0:
        raise ValueError("--max-flip-rate must be a percentage between 0 and 100")
    return value / 100.0


def evaluate_gate(
    audit: AuditResult,
    max_flip_rate: float,
    *,
    run_dir: Path,
    use_upper_bound: bool = False,
    allow_missing: bool = False,
) -> GateResult:
    rows: list[GateRow] = []
    violation = error = False
    for result in audit.configs:
        if result.config_id == audit.reference:
            continue
        if result.status != "ok" or result.vs_reference is None:
            missing = result.status == "skipped"
            status: Literal["skipped", "error"] = "skipped" if missing else "error"
            if not (missing and allow_missing):
                error = True
            rows.append(GateRow(config_id=result.config_id, status=status, detail=result.error))
            continue
        rate = result.vs_reference.flip_rate
        measured = rate.high if use_upper_bound else rate.rate
        ok = measured <= max_flip_rate
        violation |= not ok
        rows.append(
            GateRow(
                config_id=result.config_id,
                status="pass" if ok else "fail",
                flip_rate=rate.rate,
                ci_low=rate.low,
                ci_high=rate.high,
                flips=rate.k,
                n=rate.n,
            )
        )
    code = EXIT_ERROR if error else (EXIT_VIOLATION if violation else EXIT_PASS)
    if not rows:
        code = EXIT_ERROR
    return GateResult(
        max_flip_rate=max_flip_rate,
        use_upper_bound=use_upper_bound,
        reference=audit.reference,
        rows=rows,
        exit_code=code,
        run_dir=str(run_dir),
    )


_ICONS = {"pass": "✅ pass", "fail": "❌ fail", "skipped": "⏭️ skipped", "error": "⚠️ error"}


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.2f}%"


def markdown_summary(result: GateResult) -> str:
    verdict = {
        EXIT_PASS: "✅ **Picasso gate passed**",
        EXIT_VIOLATION: "❌ **Picasso gate failed**: flip rate above the limit",
        EXIT_ERROR: "⚠️ **Picasso gate error**: some configs could not be evaluated",
    }[result.exit_code]
    basis = "upper 95% Wilson bound" if result.use_upper_bound else "measured flip rate"
    lines = [
        "## Picasso cross-engine gate",
        "",
        verdict,
        "",
        f"Limit: **{_pct(result.max_flip_rate)}** ({basis}) "
        f"against reference `{result.reference}`.",
        "",
        "| Config | Status | Flip rate | 95% CI | Flips |",
        "|---|---|---|---|---|",
    ]
    for row in result.rows:
        ci = "–" if row.ci_low is None else f"{_pct(row.ci_low)} – {_pct(row.ci_high)}"
        flips = "–" if row.n is None else f"{row.flips}/{row.n}"
        lines.append(
            f"| `{row.config_id}` | {_ICONS[row.status]} | {_pct(row.flip_rate)} | {ci} | {flips} |"
        )
    details = [r for r in result.rows if r.detail]
    if details:
        lines += ["", "<details><summary>Details</summary>", ""]
        lines += [f"- `{r.config_id}`: {r.detail}" for r in details]
        lines += ["", "</details>"]
    lines += ["", f"Run directory: `{result.run_dir}`"]
    if result.report_path:
        lines.append(f"HTML report: `{result.report_path}`")
    return "\n".join(lines) + "\n"


def write_summary(result: GateResult, summary_path: Path | None) -> str:
    text = markdown_summary(result)
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text, encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with Path(step_summary).open("a", encoding="utf-8") as f:
            f.write(text)
    write_model_json(Path(result.run_dir) / "gate.json", result)
    return text
