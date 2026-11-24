"""ONNX Runtime worker: one process per engine environment.

Launched by :mod:`picasso.engines.client` inside an isolated virtual environment that holds
exactly one ONNX Runtime package. It must only import numpy, onnxruntime, pydantic, the
standard library and the protocol module, because that is all the engine environment has.
"""

from __future__ import annotations

import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import IO, Any

import numpy as np
from pydantic import ValidationError

from picasso.engines.protocol import (
    PROTOCOL_VERSION,
    REQUEST_ADAPTER,
    BenchmarkRequest,
    BenchmarkResult,
    DeviceInfo,
    EmptyResult,
    ErrorInfo,
    HelloRequest,
    HelloResult,
    LoadRequest,
    LoadResult,
    Provenance,
    Response,
    RunRequest,
    RunResult,
    SessionSpec,
    ShutdownRequest,
    TensorInfo,
    UnloadRequest,
    WorkerContext,
)

_ORT_TYPES = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(int16)": "int16",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(uint16)": "uint16",
    "tensor(bool)": "bool",
}


class WorkerFailureError(Exception):
    """An error reported to the client as a protocol error rather than a crash."""


def _safe(name: str) -> str:
    out = "".join(c if c.isalnum() or c in "._-" else "_" for c in name).strip("._")
    return out[:100] or "t"


class OrtWorker:
    def __init__(self) -> None:
        import onnxruntime as ort

        self.ort = ort
        self.context: WorkerContext | None = None
        self.sessions: dict[str, tuple[Any, LoadRequest, list[str]]] = {}
        self._next_session = 0

    # -- helpers --------------------------------------------------------------------------

    def _provenance(self, req: LoadRequest, effective: list[str]) -> Provenance:
        if self.context is None:
            raise WorkerFailureError("hello must be the first request")
        return Provenance(
            engine=self.context.engine,
            provider=self.context.provider,
            device=self.context.device,
            driver_version=self.context.driver_version,
            precision=req.precision,
            session_options=req.session,
            runtime="onnxruntime",
            runtime_version=self.ort.__version__,
            effective_providers=effective,
        )

    def _session(self, session_id: str) -> tuple[Any, LoadRequest, list[str]]:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise WorkerFailureError(f"unknown session {session_id!r}") from None

    def _feeds(self, inputs: dict[str, str]) -> dict[str, np.ndarray]:
        return {name: np.load(path, allow_pickle=False) for name, path in inputs.items()}

    # -- operations -----------------------------------------------------------------------

    def hello(self, req: HelloRequest) -> HelloResult:
        self.context = req.context
        available = list(self.ort.get_available_providers())
        devices = [DeviceInfo(ep_name=p, device_type=_device_of(p)) for p in available]
        return HelloResult(
            protocol_version=PROTOCOL_VERSION,
            worker="python-ort",
            runtime="onnxruntime",
            runtime_version=self.ort.__version__,
            host_version=f"Python {platform.python_version()} ({sys.executable})",
            pid=os.getpid(),
            available_providers=available,
            devices=devices,
            context=req.context,
        )

    def load(self, req: LoadRequest) -> LoadResult:
        if self.context is None:
            raise WorkerFailureError("hello must be the first request")
        ort = self.ort
        provider = self.context.provider
        if provider not in ort.get_available_providers():
            raise WorkerFailureError(
                f"{provider} is not available in this environment "
                f"(available: {', '.join(ort.get_available_providers())})"
            )
        so = ort.SessionOptions()
        so.graph_optimization_level = _opt_level(ort, req.session)
        so.log_severity_level = 3
        if req.session.intra_op_num_threads is not None:
            so.intra_op_num_threads = req.session.intra_op_num_threads
        so.use_deterministic_compute = req.session.deterministic_compute
        if provider == "DmlExecutionProvider":
            # DirectML does not support memory patterns or parallel execution.
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        for key, value in req.session.config_entries.items():
            so.add_session_config_entry(key, value)
        warnings: list[str] = []
        if req.session.optimized_model_path:
            so.optimized_model_filepath = req.session.optimized_model_path
        providers: list[Any] = [(provider, dict(req.session.provider_options))]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        try:
            sess = ort.InferenceSession(req.model_path, sess_options=so, providers=providers)
        except Exception as exc:
            if not req.session.optimized_model_path:
                raise
            # Compiled provider graphs often cannot be serialized; retry without saving so
            # the caller still gets a session and learns observability is unknown.
            warnings.append(f"could not save optimized model: {exc}")
            so.optimized_model_filepath = ""
            sess = ort.InferenceSession(req.model_path, sess_options=so, providers=providers)
        effective = list(sess.get_providers())
        if provider not in effective:
            raise WorkerFailureError(f"{provider} was requested but the session uses {effective}")
        saved = (
            bool(req.session.optimized_model_path)
            and Path(req.session.optimized_model_path or "").exists()
        )
        session_id = f"s{self._next_session}"
        self._next_session += 1
        self.sessions[session_id] = (sess, req, effective)
        return LoadResult(
            session_id=session_id,
            inputs=[_tensor_info(i) for i in sess.get_inputs()],
            outputs=[_tensor_info(o) for o in sess.get_outputs()],
            provenance=self._provenance(req, effective),
            optimized_model_saved=saved,
            warnings=warnings,
        )

    def run(self, req: RunRequest) -> RunResult:
        sess, load_req, effective = self._session(req.session_id)
        names = req.output_names or [o.name for o in sess.get_outputs()]
        out_root = Path(req.output_dir)
        outputs: dict[str, dict[str, str]] = {}
        latency: dict[str, float] = {}
        for sample in req.samples:
            feeds = self._feeds(sample.inputs)
            start = time.perf_counter()
            values = sess.run(names, feeds)
            latency[sample.sample_id] = (time.perf_counter() - start) * 1000.0
            sample_dir = out_root / _safe(sample.sample_id)
            sample_dir.mkdir(parents=True, exist_ok=True)
            paths: dict[str, str] = {}
            for index, (name, value) in enumerate(zip(names, values, strict=True)):
                # The index prefix keeps file names unique when two tensor names sanitize
                # to the same string.
                path = sample_dir / f"{index:03d}_{_safe(name)}.npy"
                np.save(path, np.asarray(value), allow_pickle=False)
                paths[name] = str(path)
            outputs[sample.sample_id] = paths
        return RunResult(
            outputs=outputs, latency_ms=latency, provenance=self._provenance(load_req, effective)
        )

    def benchmark(self, req: BenchmarkRequest) -> BenchmarkResult:
        sess, load_req, effective = self._session(req.session_id)
        feeds = self._feeds(req.inputs)
        for _ in range(max(0, req.warmup)):
            sess.run(None, feeds)
        times: list[float] = []
        for _ in range(max(1, req.iterations)):
            start = time.perf_counter()
            sess.run(None, feeds)
            times.append((time.perf_counter() - start) * 1000.0)
        arr = np.asarray(times)
        return BenchmarkResult(
            iterations=len(times),
            mean_ms=float(arr.mean()),
            p50_ms=float(np.percentile(arr, 50)),
            p90_ms=float(np.percentile(arr, 90)),
            min_ms=float(arr.min()),
            provenance=self._provenance(load_req, effective),
        )

    def unload(self, req: UnloadRequest) -> EmptyResult:
        self._session(req.session_id)
        del self.sessions[req.session_id]
        return EmptyResult()


def _device_of(provider: str) -> str:
    return {
        "CPUExecutionProvider": "cpu",
        "DmlExecutionProvider": "gpu",
        "CUDAExecutionProvider": "gpu",
        "QNNExecutionProvider": "npu",
        "VitisAIExecutionProvider": "npu",
        "OpenVINOExecutionProvider": "configurable",
    }.get(provider, "unknown")


def _opt_level(ort: Any, session: SessionSpec) -> Any:
    levels = ort.GraphOptimizationLevel
    return {
        "disable": levels.ORT_DISABLE_ALL,
        "basic": levels.ORT_ENABLE_BASIC,
        "extended": levels.ORT_ENABLE_EXTENDED,
        "all": levels.ORT_ENABLE_ALL,
    }[session.graph_optimization_level]


def _tensor_info(arg: Any) -> TensorInfo:
    shape = [d if isinstance(d, int | str) else None for d in (arg.shape or [])]
    return TensorInfo(name=arg.name, dtype=_ORT_TYPES.get(arg.type, arg.type), shape=shape)


def serve(stdin: IO[str], stdout: IO[str]) -> int:
    worker: OrtWorker | None = None
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        req_id = -1
        try:
            req = REQUEST_ADAPTER.validate_json(line)
            req_id = req.id
            if worker is None:
                worker = OrtWorker()
            result: Any
            if isinstance(req, HelloRequest):
                result = worker.hello(req)
            elif isinstance(req, LoadRequest):
                result = worker.load(req)
            elif isinstance(req, RunRequest):
                result = worker.run(req)
            elif isinstance(req, BenchmarkRequest):
                result = worker.benchmark(req)
            elif isinstance(req, UnloadRequest):
                result = worker.unload(req)
            else:
                assert isinstance(req, ShutdownRequest)
                _send(stdout, Response(id=req_id, ok=True, result={}))
                return 0
            _send(stdout, Response(id=req_id, ok=True, result=result.model_dump(mode="json")))
        except ValidationError as exc:
            _send(stdout, _error(req_id, "InvalidRequest", str(exc)))
        except WorkerFailureError as exc:
            _send(stdout, _error(req_id, "WorkerFailure", str(exc)))
        except Exception as exc:  # noqa: BLE001 - every failure must become a protocol error
            traceback.print_exc(file=sys.stderr)
            _send(stdout, _error(req_id, type(exc).__name__, str(exc)))
    return 0


def _error(req_id: int, kind: str, message: str) -> Response:
    return Response(id=req_id, ok=False, error=ErrorInfo(type=kind, message=message))


def _send(stdout: IO[str], response: Response) -> None:
    stdout.write(response.model_dump_json() + "\n")
    stdout.flush()


def main() -> int:
    # Native libraries sometimes print to file descriptor 1. Keep a private duplicate for
    # protocol messages and point fd 1 at stderr so stray output cannot corrupt the stream.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    out = os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n")
    sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    return serve(sys.stdin, out)


if __name__ == "__main__":
    raise SystemExit(main())
