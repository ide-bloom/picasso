from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

import synthetic
from picasso.audit import AuditResult, ConfigResult
from picasso.cli import app
from picasso.gate.gate import (
    EXIT_ERROR,
    EXIT_PASS,
    EXIT_VIOLATION,
    evaluate_gate,
    markdown_summary,
    parse_rate,
    write_summary,
)
from picasso.report.html import build_report
from picasso.run import Run

runner = CliRunner()


def test_parse_rate() -> None:
    assert parse_rate("1.5") == pytest.approx(0.015)
    assert parse_rate("2%") == pytest.approx(0.02)
    with pytest.raises(ValueError, match="between 0 and 100"):
        parse_rate("150")


def test_gate_exit_codes_and_summary(
    planted: tuple[Run, AuditResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, audit = planted
    strict = evaluate_gate(audit, 0.01, run_dir=run.path)
    assert strict.exit_code == EXIT_VIOLATION
    assert {r.config_id: r.status for r in strict.rows} == {"cpu-fp16": "pass", "cpu-int8": "fail"}
    loose = evaluate_gate(audit, 0.9, run_dir=run.path)
    assert loose.exit_code == EXIT_PASS
    # The upper Wilson bound is stricter than the point estimate.
    rate = audit.result("cpu-int8").vs_reference.flip_rate  # type: ignore[union-attr]
    between = (rate.rate + rate.high) / 2
    assert evaluate_gate(audit, between, run_dir=run.path).exit_code == EXIT_PASS
    assert (
        evaluate_gate(audit, between, run_dir=run.path, use_upper_bound=True).exit_code
        == EXIT_VIOLATION
    )

    step = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(step))
    text = write_summary(strict, tmp_path / "summary.md")
    assert "Picasso gate failed" in text
    assert "| `cpu-int8` | ❌ fail |" in text
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == text
    assert step.read_text(encoding="utf-8") == text
    assert (run.path / "gate.json").exists()


def test_gate_errors_on_missing_engines(planted: tuple[Run, AuditResult]) -> None:
    run, audit = planted
    skipped = ConfigResult(
        config_id="qnn-int8",
        engine="qnn",
        precision="int8",
        opt_level="all",
        status="skipped",
        error="no engine environment",
    )
    with_missing = audit.model_copy(update={"configs": [*audit.configs, skipped]})
    result = evaluate_gate(with_missing, 0.9, run_dir=run.path)
    assert result.exit_code == EXIT_ERROR
    assert "no engine environment" in markdown_summary(result)
    assert (
        evaluate_gate(with_missing, 0.9, run_dir=run.path, allow_missing=True).exit_code
        == EXIT_PASS
    )


def test_report_contains_every_section(planted: tuple[Run, AuditResult]) -> None:
    run, _ = planted
    path = build_report(run)
    html = path.read_text(encoding="utf-8")
    for needle in (
        "Agreement",
        "Pairwise agreement heatmap",
        "Per-class flip rates",
        "Environment",
        "<svg",
        "cpu-int8",
    ):
        assert needle in html
    # Offline: no external scripts, styles or images (XML namespace URIs are not fetched).
    for attr in ('src="http', "src='http", 'href="http', "url(http"):
        assert attr not in html
    data = json.loads((run.path / "report.json").read_text(encoding="utf-8"))
    assert data["audit"]["reference"] == "cpu-fp32"
    assert data["manifest"]["seed"] == 0


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    root = tmp_path_factory.mktemp("cli")
    model = synthetic.save(synthetic.cnn(planted=True, logit_scale=3.0), root / "classifier.onnx")
    images = synthetic.write_images(root / "images", 150, labels=3)
    return root, model, images


def test_cli_end_to_end(demo: tuple[Path, Path, Path]) -> None:
    root, model, images = demo
    runs = root / "runs"
    res = runner.invoke(
        app,
        [
            "audit",
            str(model),
            "--data",
            str(images),
            "--task",
            "classification",
            "--precisions",
            "fp32,int8",
            "--runs-dir",
            str(runs),
            "--name",
            "e2e",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "cpu-int8" in res.output
    run_dir = runs / "e2e"

    res = runner.invoke(app, ["flips", str(run_dir), "--budget", "20", "--starts", "1"])
    assert res.exit_code == 0, res.output
    assert "natural" in res.output

    res = runner.invoke(app, ["bisect", str(run_dir), "--pair", "cpu-fp32:cpu-int8"])
    assert res.exit_code == 0, res.output
    assert "top local contributors: planted_conv" in res.output

    res = runner.invoke(
        app, ["repair", str(run_dir), "--max-candidates", "2", "--latency-budget", "10"]
    )
    assert res.exit_code == 0, res.output
    assert "best: exclude-planted_conv" in res.output

    res = runner.invoke(app, ["report", str(run_dir)])
    assert res.exit_code == 0, res.output
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Bisection" in html and "Repair" in html and "Flips" in html


def test_cli_gate_exit_codes(demo: tuple[Path, Path, Path]) -> None:
    root, model, images = demo
    common = [
        str(model),
        "--data",
        str(images),
        "--task",
        "classification",
        "--precisions",
        "fp32,int8",
        "--runs-dir",
        str(root / "gate-runs"),
        "--max-samples",
        "60",
    ]
    summary = root / "summary.md"
    res = runner.invoke(app, ["gate", *common, "--max-flip-rate", "1", "--summary", str(summary)])
    assert res.exit_code == EXIT_VIOLATION, res.output
    assert "Picasso gate failed" in summary.read_text(encoding="utf-8")
    res = runner.invoke(app, ["gate", *common, "--max-flip-rate", "90", "--no-report"])
    assert res.exit_code == EXIT_PASS, res.output
    res = runner.invoke(app, ["gate", *common, "--max-flip-rate", "90", "--engines", "nope"])
    assert res.exit_code == EXIT_ERROR


def test_cli_misc(tmp_path: Path) -> None:
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0 and "picasso" in res.output
    res = runner.invoke(app, ["engines"])
    assert res.exit_code == 0, res.output
    assert "cpu" in res.output
    res = runner.invoke(app, ["report", str(tmp_path)])
    assert res.exit_code == 2
    res = runner.invoke(app, ["doctor"])
    assert res.exit_code == 0, res.output
    assert "engine: cpu" in res.output


def test_cli_rejects_bad_options(demo: tuple[Path, Path, Path]) -> None:
    _, model, images = demo
    res = runner.invoke(app, ["audit", str(model), "--data", str(images), "--task", "poetry"])
    assert res.exit_code == 2
    for bad in ("openvino-device_type", "nope:key=value"):
        res = runner.invoke(
            app,
            [
                "audit",
                str(model),
                "--data",
                str(images),
                "--task",
                "classification",
                "--provider-option",
                bad,
            ],
        )
        assert res.exit_code == 2
    res = runner.invoke(
        app,
        [
            "audit",
            str(model),
            "--data",
            str(images),
            "--task",
            "classification",
            "--precisions",
            "int4",
        ],
    )
    assert res.exit_code == 2
    assert os.environ.get("GITHUB_STEP_SUMMARY") is None
