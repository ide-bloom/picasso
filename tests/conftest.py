from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synthetic
from picasso.adapters import TaskConfig
from picasso.audit import AuditResult, execute_audit, plan_configs, prepare_run
from picasso.data.config import DataConfig
from picasso.engines.envs import EnvironmentManager
from picasso.run import Run


@pytest.fixture(autouse=True)
def _isolated_engines(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tests must never pick up a developer's installed engine environments.
    monkeypatch.setenv("PICASSO_ENGINES_DIR", str(tmp_path_factory.mktemp("engines")))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def run_audit(
    root: Path,
    model_path: Path,
    data: Path,
    task: TaskConfig,
    precisions: tuple[str, ...] = ("fp32", "int8"),
    **data_kwargs: object,
) -> tuple[Run, AuditResult]:
    configs = plan_configs(["cpu"], precisions)  # type: ignore[arg-type]
    run = prepare_run(
        model_path,
        DataConfig.model_validate({"path": data, **data_kwargs}),
        task,
        configs,
        reference="cpu-fp32",
        runs_dir=root / "runs",
    )
    return run, execute_audit(run, envs=EnvironmentManager(root / "engines"))


@pytest.fixture(scope="session")
def planted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Run, AuditResult]]:
    """The planted-layer scenario: a CNN whose INT8 variant flips because of one layer."""
    root = tmp_path_factory.mktemp("planted")
    model = synthetic.save(synthetic.cnn(planted=True, logit_scale=3.0), root / "planted.onnx")
    images = synthetic.write_images(root / "images", 240, labels=3)
    yield run_audit(
        root, model, images, TaskConfig(task="classification"), ("fp32", "fp16", "int8")
    )


@pytest.fixture(scope="session")
def small_margin(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Run, AuditResult]]:
    """A healthy CNN whose logits are scaled down so every decision has a small margin."""
    root = tmp_path_factory.mktemp("margin")
    model = synthetic.save(synthetic.cnn(seed=3, logit_scale=0.05), root / "margin.onnx")
    images = synthetic.write_images(root / "images", 60, seed=5)
    yield run_audit(root, model, images, TaskConfig(task="classification"))
