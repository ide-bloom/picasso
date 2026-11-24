from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import synthetic
from picasso.engines.client import (
    EngineUnavailableError,
    WorkerClient,
    WorkerCrashedError,
    WorkerError,
    WorkerPool,
    WorkerTimeoutError,
    stage_python_worker,
    worker_command,
)
from picasso.engines.envs import EnvironmentManager
from picasso.engines.protocol import (
    REQUEST_ADAPTER,
    HelloRequest,
    LoadRequest,
    SessionSpec,
    WorkerContext,
)
from picasso.engines.registry import get_engine

CPU_CONTEXT = WorkerContext(engine="cpu", provider="CPUExecutionProvider", device="cpu")


def cpu_client(tmp_path: Path, name: str = "w", timeout: float = 120) -> WorkerClient:
    command = worker_command(
        get_engine("cpu"), EnvironmentManager(tmp_path / "engines"), tmp_path / name / "stage"
    )
    return WorkerClient(command, CPU_CONTEXT, tmp_path / name, timeout=timeout)


def test_requests_validate_and_round_trip() -> None:
    req = LoadRequest(
        id=3,
        model_path="m.onnx",
        precision="int8",
        session=SessionSpec(graph_optimization_level="basic"),
    )
    parsed = REQUEST_ADAPTER.validate_json(req.model_dump_json())
    assert parsed == req
    with pytest.raises(ValueError, match="extra"):
        REQUEST_ADAPTER.validate_json(
            '{"op": "hello", "id": 1, "bogus": 1, '
            '"context": {"engine": "x", "provider": "y", "device": "z"}}'
        )


def test_round_trip_load_run_benchmark(tmp_path: Path) -> None:
    model = synthetic.save(synthetic.mlp(), tmp_path / "mlp.onnx")
    x = np.random.default_rng(0).standard_normal((1, 6)).astype(np.float32)
    with cpu_client(tmp_path) as client:
        assert client.hello_result is not None
        assert "CPUExecutionProvider" in client.hello_result.available_providers
        loaded = client.load(model, "fp32", SessionSpec(graph_optimization_level="disable"))
        assert [t.name for t in loaded.inputs] == ["x"]
        prov = loaded.provenance
        assert (prov.engine, prov.provider, prov.device, prov.precision) == (
            "cpu",
            "CPUExecutionProvider",
            "cpu",
            "fp32",
        )
        assert prov.session_options.graph_optimization_level == "disable"
        out = client.run_arrays(loaded.session_id, [{"x": x}, {"x": x * 2}])
        assert len(out) == 2 and out[0]["logits"].shape == (1, 3)
        bench = client.benchmark(loaded.session_id, {"x": x}, warmup=1, iterations=3)
        assert bench.iterations == 3 and bench.min_ms <= bench.mean_ms
        client.unload(loaded.session_id)
        with pytest.raises(WorkerError, match="unknown session"):
            client.unload(loaded.session_id)


def test_errors_are_reported_without_killing_the_worker(tmp_path: Path) -> None:
    with cpu_client(tmp_path) as client:
        with pytest.raises(WorkerError) as info:
            client.load(tmp_path / "missing.onnx", "fp32", SessionSpec())
        assert info.value.kind != "Crashed"
        response = client.request_raw("{not json", req_id=-1)
        assert not response.ok and response.error is not None
        assert response.error.type == "InvalidRequest"
        assert client.alive


def test_unavailable_provider_is_an_error(tmp_path: Path) -> None:
    model = synthetic.save(synthetic.mlp(), tmp_path / "mlp.onnx")
    command = worker_command(
        get_engine("cpu"), EnvironmentManager(tmp_path / "engines"), tmp_path / "s"
    )
    context = WorkerContext(engine="fake", provider="NoSuchExecutionProvider", device="npu")
    with (
        WorkerClient(command, context, tmp_path / "w") as client,
        pytest.raises(WorkerError, match="not available"),
    ):
        client.load(model, "fp32", SessionSpec())


def test_load_before_hello_fails(tmp_path: Path) -> None:
    command = worker_command(
        get_engine("cpu"), EnvironmentManager(tmp_path / "engines"), tmp_path / "s"
    )
    raw = LoadRequest(id=99, model_path="x", precision="fp32").model_dump_json()
    proc = subprocess.run(
        command, input=raw + "\n", capture_output=True, text=True, timeout=120, check=False
    )
    assert '"ok":false' in proc.stdout
    assert "hello must be the first request" in proc.stdout


def _fake_worker(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json, sys, time\nfor line in sys.stdin:\n    req = json.loads(line)\n" + body,
        encoding="utf-8",
    )
    return [sys.executable, str(script)]


HELLO_REPLY = (
    "    if req['op'] == 'hello':\n"
    "        res = {'protocol_version': 1, 'worker': 'fake', 'runtime': 'none',"
    " 'runtime_version': '0',"
    " 'host_version': 'x', 'pid': 1, 'available_providers': [], 'context': req['context']}\n"
    "        print(json.dumps({'id': req['id'], 'ok': True, 'result': res}), flush=True)\n"
    "        continue\n"
)


def test_timeout_kills_a_hung_worker(tmp_path: Path) -> None:
    command = _fake_worker(tmp_path, HELLO_REPLY + "    time.sleep(60)\n")
    client = WorkerClient(command, CPU_CONTEXT, tmp_path / "w", timeout=1.0)
    client.start()
    start = time.monotonic()
    with pytest.raises(WorkerTimeoutError):
        client.load(tmp_path / "m.onnx", "fp32", SessionSpec())
    assert time.monotonic() - start < 10
    time.sleep(0.5)
    assert not client.alive
    client.close()


def test_crash_is_detected_with_stderr(tmp_path: Path) -> None:
    command = _fake_worker(
        tmp_path, HELLO_REPLY + "    sys.stderr.write('boom from worker\\n'); sys.exit(3)\n"
    )
    client = WorkerClient(command, CPU_CONTEXT, tmp_path / "w", timeout=30)
    client.start()
    with pytest.raises(WorkerCrashedError, match="boom from worker"):
        client.load(tmp_path / "m.onnx", "fp32", SessionSpec())
    client.close()


def test_protocol_version_mismatch(tmp_path: Path) -> None:
    body = HELLO_REPLY.replace("'protocol_version': 1", "'protocol_version': 99")
    client = WorkerClient(_fake_worker(tmp_path, body), CPU_CONTEXT, tmp_path / "w", timeout=30)
    with pytest.raises(WorkerError, match="protocol 99"):
        client.start()


def test_stray_stdout_from_native_code_does_not_corrupt_the_stream(tmp_path: Path) -> None:
    # The worker moves fd 1 to stderr, so print() inside the worker cannot break framing.
    stage = tmp_path / "stage"
    bootstrap = stage_python_worker(stage)
    bootstrap.write_text(
        "print('noise before main')\n" + bootstrap.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with WorkerClient(
        [sys.executable, "-I", str(bootstrap)], CPU_CONTEXT, tmp_path / "w"
    ) as client:
        assert client.hello_result is not None


def test_two_workers_side_by_side(tmp_path: Path) -> None:
    """Two worker processes run concurrently with separate scratch directories."""
    models = {
        "a": synthetic.save(synthetic.mlp(seed=1), tmp_path / "a.onnx"),
        "b": synthetic.save(synthetic.mlp(seed=2), tmp_path / "b.onnx"),
    }
    x = np.ones((1, 6), np.float32)
    results: dict[str, tuple[int, np.ndarray]] = {}

    def work(name: str) -> None:
        with cpu_client(tmp_path, name) as client:
            loaded = client.load(models[name], "fp32", SessionSpec())
            outs = [
                client.run_arrays(loaded.session_id, [{"x": x}])[0]["logits"] for _ in range(20)
            ]
            assert all(np.array_equal(o, outs[0]) for o in outs)
            assert client.hello_result is not None
            results[name] = (client.hello_result.pid, outs[0])

    threads = [threading.Thread(target=work, args=(n,)) for n in models]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert set(results) == {"a", "b"}
    assert results["a"][0] != results["b"][0]
    assert not np.array_equal(results["a"][1], results["b"][1])


def test_worker_command_for_unavailable_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envs = EnvironmentManager(tmp_path / "engines")
    monkeypatch.delenv("PICASSO_WINML_WORKER", raising=False)
    with pytest.raises(EngineUnavailableError):
        worker_command(
            get_engine("qnn" if sys.platform == "win32" else "dml"), envs, tmp_path / "s"
        )
    with pytest.raises(EngineUnavailableError):
        worker_command(get_engine("winml-cpu"), envs, tmp_path / "s")


def test_pool_reuses_workers(tmp_path: Path) -> None:
    with WorkerPool(tmp_path / "scratch", EnvironmentManager(tmp_path / "engines")) as pool:
        first = pool.get(get_engine("cpu"))
        assert pool.get(get_engine("cpu")) is first


@pytest.mark.network
@pytest.mark.skipif(
    os.environ.get("PICASSO_TEST_NETWORK") != "1" or shutil.which("uv") is None,
    reason="set PICASSO_TEST_NETWORK=1 (and install uv) to build isolated engine environments",
)
def test_isolated_environments_run_side_by_side(tmp_path: Path) -> None:
    """Two engine environments with different onnxruntime versions, used concurrently."""
    model = synthetic.save(synthetic.mlp(), tmp_path / "mlp.onnx")
    versions = {"new": None, "old": "1.24.4"}
    clients: dict[str, WorkerClient] = {}
    for label, version in versions.items():
        envs = EnvironmentManager(tmp_path / f"engines-{label}")
        installed = envs.install(get_engine("cpu"), version)
        assert Path(installed.python).is_relative_to(envs.root)
        clients[label] = WorkerClient(
            worker_command(get_engine("cpu"), envs, tmp_path / label / "stage"),
            CPU_CONTEXT,
            tmp_path / label,
        )
    try:
        hellos = {label: c.start() for label, c in clients.items()}
        assert hellos["old"].runtime_version == "1.24.4"
        assert hellos["new"].runtime_version != "1.24.4"
        assert hellos["old"].host_version != hellos["new"].host_version
        x = np.ones((1, 6), np.float32)
        outs = []
        for c in clients.values():
            loaded = c.load(model, "fp32", SessionSpec())
            outs.append(c.run_arrays(loaded.session_id, [{"x": x}])[0]["logits"])
        np.testing.assert_allclose(outs[0], outs[1], rtol=1e-5)
    finally:
        for c in clients.values():
            c.close()


def test_hello_request_requires_context() -> None:
    with pytest.raises(ValueError, match="context"):
        HelloRequest.model_validate({"id": 1})
