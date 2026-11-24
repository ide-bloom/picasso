"""The Windows ML worker, driven through the same client as the Python workers."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import synthetic
from picasso.engines.client import WorkerError, WorkerPool
from picasso.engines.envs import WINML_EXE, EnvironmentManager
from picasso.engines.protocol import SessionSpec
from picasso.engines.registry import get_engine

pytestmark = pytest.mark.windows

REPO = Path(__file__).resolve().parents[1]


def _worker_path() -> Path | None:
    override = os.environ.get("PICASSO_WINML_WORKER")
    if override:
        return Path(override)
    for candidate in (
        REPO / ".engines" / "winml" / WINML_EXE,
        *sorted((REPO / "winml").rglob(f"publish/{WINML_EXE}")),
    ):
        if candidate.exists():
            return candidate
    return None


@pytest.fixture(scope="module")
def winml_worker() -> Path:
    if os.name != "nt":
        pytest.skip("Windows ML only runs on Windows")
    exe = _worker_path()
    if exe is None or not exe.exists():
        if os.environ.get("CI"):
            pytest.fail("the Windows ML worker must be built in CI (set PICASSO_WINML_WORKER)")
        pytest.skip("Windows ML worker not built; run `picasso engines --install winml`")
    return exe


def _run(tmp_path: Path, exe: Path, engine: str) -> tuple[np.ndarray, list[str]]:
    os.environ["PICASSO_WINML_WORKER"] = str(exe)
    model = synthetic.save(synthetic.cnn(), tmp_path / "cnn.onnx")
    x = (synthetic.smooth_images(1)[0].astype(np.float32) / 255).transpose(2, 0, 1)[None]
    with WorkerPool(tmp_path / "scratch", EnvironmentManager(tmp_path / "engines")) as pool:
        client = pool.get(get_engine(engine))
        loaded = client.load(model, "fp32", SessionSpec())
        out = client.run_arrays(loaded.session_id, [{"image": x}])[0]["logits"]
        return out, loaded.provenance.effective_providers


def _reference(tmp_path: Path) -> np.ndarray:
    import onnxruntime as ort

    model = synthetic.save(synthetic.cnn(), tmp_path / "ref.onnx")
    x = (synthetic.smooth_images(1)[0].astype(np.float32) / 255).transpose(2, 0, 1)[None]
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    return np.asarray(session.run(None, {"image": x})[0])


def test_winml_cpu_runs_a_model(
    tmp_path: Path, winml_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PICASSO_WINML_WORKER", str(winml_worker))
    out, providers = _run(tmp_path, winml_worker, "winml-cpu")
    assert providers == ["CPUExecutionProvider"]
    np.testing.assert_allclose(out, _reference(tmp_path), rtol=1e-4, atol=1e-4)


def test_winml_directml_when_an_adapter_exists(
    tmp_path: Path, winml_worker: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PICASSO_WINML_WORKER", str(winml_worker))
    try:
        out, providers = _run(tmp_path, winml_worker, "winml-gpu")
    except WorkerError as exc:
        # The worker refuses software adapters (WARP / Microsoft Basic Render Driver), which
        # is all most hosted runners expose; that is "no usable adapter", reported as a skip.
        if "no GPU execution provider device" in exc.message:
            pytest.skip(f"no usable DirectML adapter on this runner: {exc.message}")
        raise
    assert providers[0] == "DmlExecutionProvider"
    np.testing.assert_allclose(out, _reference(tmp_path), rtol=1e-2, atol=1e-2)
