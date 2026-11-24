"""Client side of the worker protocol: launches workers and exchanges messages."""

from __future__ import annotations

import contextlib
import itertools
import queue
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import IO, Self, TypeVar

import numpy as np
from pydantic import BaseModel

import picasso
from picasso.engines.envs import EnvironmentManager
from picasso.engines.protocol import (
    PROTOCOL_VERSION,
    BenchmarkRequest,
    BenchmarkResult,
    EmptyResult,
    HelloRequest,
    HelloResult,
    LoadRequest,
    LoadResult,
    Response,
    RunRequest,
    RunResult,
    RunSample,
    SessionSpec,
    ShutdownRequest,
    UnloadRequest,
    WorkerContext,
)
from picasso.engines.registry import EngineSpec, platform_supported

T = TypeVar("T", bound=BaseModel)

DEFAULT_TIMEOUT = 600.0

_STAGED_FILES = (
    "__init__.py",
    "engines/__init__.py",
    "engines/protocol.py",
    "workers/__init__.py",
    "workers/ort_worker.py",
)

_BOOTSTRAP = """\
import sys
from pathlib import Path

# -I removes the script directory from sys.path; add back only the staged package.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from picasso.workers.ort_worker import main

raise SystemExit(main())
"""


class WorkerError(RuntimeError):
    """The worker reported an error for a request."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class WorkerTimeoutError(WorkerError):
    def __init__(self, message: str) -> None:
        super().__init__("Timeout", message)


class WorkerCrashedError(WorkerError):
    def __init__(self, message: str) -> None:
        super().__init__("Crashed", message)


class EngineUnavailableError(RuntimeError):
    """The engine cannot run on this machine or has no environment yet."""


def stage_python_worker(dest: Path) -> Path:
    """Copy the minimal worker package into ``dest`` and return the bootstrap script.

    The worker runs with ``python -I`` in an environment that does not have Picasso
    installed, so only the protocol and worker modules travel with it. Nothing from the
    host's site-packages leaks in, which keeps provider packages isolated.
    """
    package_root = Path(picasso.__file__).resolve().parent
    for rel in _STAGED_FILES:
        target = dest / "picasso" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package_root / rel, target)
    bootstrap = dest / "run_worker.py"
    bootstrap.write_text(_BOOTSTRAP, encoding="utf-8")
    return bootstrap


def worker_command(spec: EngineSpec, envs: EnvironmentManager, stage_dir: Path) -> list[str]:
    ok, reason = platform_supported(spec)
    if not ok:
        raise EngineUnavailableError(f"{spec.name}: {reason}")
    if spec.kind == "winml":
        exe = envs.winml_worker()
        if exe is None:
            raise EngineUnavailableError(
                f"{spec.name}: Windows ML worker not found; run `picasso engines --install winml`"
                " or set PICASSO_WINML_WORKER"
            )
        return [str(exe)]
    interpreter = envs.interpreter(spec)
    if interpreter is None:
        hint = spec.install_hint or f"run `picasso engines --install {spec.name}`"
        raise EngineUnavailableError(f"{spec.name}: no engine environment ({hint})")
    bootstrap = stage_python_worker(stage_dir)
    return [str(interpreter), "-I", str(bootstrap)]


class WorkerClient:
    """A running worker process speaking the JSON-lines protocol."""

    def __init__(
        self,
        command: Sequence[str],
        context: WorkerContext,
        scratch: Path,
        *,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.command = list(command)
        self.context = context
        self.scratch = scratch
        self.timeout = timeout
        self.hello_result: HelloResult | None = None
        self._ids = itertools.count(1)
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_path = scratch / f"worker-{context.engine}.log"
        self._stderr_file: IO[str] | None = None
        self._input_counter = itertools.count()

    # -- lifecycle ------------------------------------------------------------------------

    def start(self) -> HelloResult:
        self.scratch.mkdir(parents=True, exist_ok=True)
        self._stderr_file = self._stderr_path.open("a", encoding="utf-8")
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        threading.Thread(target=self._pump, args=(self._proc.stdout,), daemon=True).start()
        hello = self._request(HelloRequest(id=next(self._ids), context=self.context), HelloResult)
        if hello.protocol_version != PROTOCOL_VERSION:
            self.close()
            raise WorkerError(
                "ProtocolMismatch",
                f"worker speaks protocol {hello.protocol_version}, expected {PROTOCOL_VERSION}",
            )
        self.hello_result = hello
        return hello

    def _pump(self, stream: IO[str] | None) -> None:
        if stream is None:
            return
        for line in stream:
            self._lines.put(line)
        self._lines.put(None)

    def close(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                self._send_line(ShutdownRequest(id=next(self._ids)).model_dump_json())
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired, WorkerError):
                proc.kill()
                proc.wait(timeout=10)
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
        if self._stderr_file is not None:
            self._stderr_file.close()
            self._stderr_file = None
        self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # -- transport ------------------------------------------------------------------------

    def _stderr_tail(self, lines: int = 20) -> str:
        if self._stderr_file is not None:
            self._stderr_file.flush()
        try:
            text = self._stderr_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _send_line(self, line: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise WorkerCrashedError(f"worker is not running\n{self._stderr_tail()}")
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        except OSError as exc:
            raise WorkerCrashedError(f"{exc}\n{self._stderr_tail()}") from exc

    def request_raw(self, payload: str, req_id: int, timeout: float | None = None) -> Response:
        self._send_line(payload)
        wait = self.timeout if timeout is None else timeout
        while True:
            try:
                line = self._lines.get(timeout=wait)
            except queue.Empty:
                # A hung native call cannot be interrupted, so the only safe recovery is to
                # kill the process; the caller sees a timeout and may start a new worker.
                if self._proc is not None:
                    self._proc.kill()
                raise WorkerTimeoutError(
                    f"{self.context.engine}: no response within {wait:.0f}s"
                ) from None
            if line is None:
                raise WorkerCrashedError(
                    f"{self.context.engine}: worker exited\n{self._stderr_tail()}"
                )
            line = line.strip()
            if not line:
                continue
            response = Response.model_validate_json(line)
            if response.id in (req_id, -1):
                return response

    def _request(self, req: BaseModel, result_type: type[T], timeout: float | None = None) -> T:
        req_id = int(getattr(req, "id"))  # noqa: B009 - every request model has an id
        response = self.request_raw(req.model_dump_json(), req_id, timeout)
        if not response.ok:
            err = response.error
            raise WorkerError(err.type if err else "Unknown", err.message if err else "")
        return result_type.model_validate(response.result or {})

    # -- operations -----------------------------------------------------------------------

    def load(self, model_path: Path, precision: str, session: SessionSpec) -> LoadResult:
        req = LoadRequest(
            id=next(self._ids), model_path=str(model_path), precision=precision, session=session
        )
        return self._request(req, LoadResult)

    def run_files(
        self,
        session_id: str,
        samples: Sequence[RunSample],
        output_dir: Path,
        output_names: list[str] | None = None,
    ) -> RunResult:
        req = RunRequest(
            id=next(self._ids),
            session_id=session_id,
            samples=list(samples),
            output_dir=str(output_dir),
            output_names=output_names,
        )
        return self._request(req, RunResult)

    def write_inputs(self, arrays: dict[str, np.ndarray]) -> dict[str, str]:
        folder = self.scratch / "inputs" / f"i{next(self._input_counter)}"
        folder.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}
        for idx, (name, value) in enumerate(arrays.items()):
            path = folder / f"{idx:03d}.npy"
            np.save(path, value, allow_pickle=False)
            paths[name] = str(path)
        return paths

    def run_arrays(
        self,
        session_id: str,
        batch: Sequence[dict[str, np.ndarray]],
        output_names: list[str] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        """Run in-memory inputs; arrays travel through .npy files in the scratch directory."""
        samples = [
            RunSample(sample_id=f"x{i}", inputs=self.write_inputs(arrays))
            for i, arrays in enumerate(batch)
        ]
        out_dir = Path(tempfile.mkdtemp(prefix="out", dir=self.scratch))
        try:
            result = self.run_files(session_id, samples, out_dir, output_names)
            return [
                {
                    name: np.load(path, allow_pickle=False)
                    for name, path in result.outputs[s.sample_id].items()
                }
                for s in samples
            ]
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
            for s in samples:
                for path in s.inputs.values():
                    Path(path).unlink(missing_ok=True)

    def benchmark(
        self, session_id: str, inputs: dict[str, np.ndarray], warmup: int = 3, iterations: int = 20
    ) -> BenchmarkResult:
        req = BenchmarkRequest(
            id=next(self._ids),
            session_id=session_id,
            inputs=self.write_inputs(inputs),
            warmup=warmup,
            iterations=iterations,
        )
        return self._request(req, BenchmarkResult)

    def unload(self, session_id: str) -> None:
        self._request(UnloadRequest(id=next(self._ids), session_id=session_id), EmptyResult)


class WorkerPool:
    """One worker per engine, started lazily and shared by every config on that engine."""

    def __init__(
        self,
        scratch: Path,
        envs: EnvironmentManager | None = None,
        *,
        driver_versions: dict[str, str | None] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.scratch = scratch
        self.envs = envs or EnvironmentManager()
        self.driver_versions = driver_versions or {}
        self.timeout = timeout
        self._workers: dict[str, WorkerClient] = {}

    def get(self, spec: EngineSpec) -> WorkerClient:
        client = self._workers.get(spec.name)
        if client is not None and client.alive:
            return client
        scratch = self.scratch / f"worker-{spec.name}"
        command = worker_command(spec, self.envs, scratch / "stage")
        context = WorkerContext(
            engine=spec.name,
            provider=spec.provider,
            device=spec.device,
            driver_version=self.driver_versions.get(spec.device),
        )
        client = WorkerClient(command, context, scratch, timeout=self.timeout)
        client.start()
        self._workers[spec.name] = client
        return client

    def close(self) -> None:
        for client in self._workers.values():
            client.close()
        self._workers.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
