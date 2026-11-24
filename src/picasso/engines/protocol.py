"""Worker protocol: JSON control messages over stdin/stdout, tensors as .npy files.

This module must only depend on pydantic and the standard library, because it is staged
into every isolated engine environment next to the Python worker.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

PROTOCOL_VERSION = 1

OptLevel = Literal["disable", "basic", "extended", "all"]
OPT_LEVELS: tuple[OptLevel, ...] = ("disable", "basic", "extended", "all")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionSpec(_Model):
    """Session options sent with every load and echoed in every result's provenance."""

    graph_optimization_level: OptLevel = "all"
    intra_op_num_threads: int | None = None
    deterministic_compute: bool = True
    provider_options: dict[str, str] = Field(default_factory=dict)
    config_entries: dict[str, str] = Field(default_factory=dict)
    # When set, the worker asks the runtime to save the optimized graph here. Bisection
    # uses it to learn which tensors survive provider fusion.
    optimized_model_path: str | None = None


class WorkerContext(_Model):
    engine: str
    provider: str
    device: str
    driver_version: str | None = None


class Provenance(_Model):
    engine: str
    provider: str
    device: str
    driver_version: str | None
    precision: str
    session_options: SessionSpec
    runtime: str
    runtime_version: str
    effective_providers: list[str] = Field(default_factory=list)


class TensorInfo(_Model):
    name: str
    dtype: str
    shape: list[int | str | None]


class DeviceInfo(_Model):
    ep_name: str
    device_type: str
    vendor: str | None = None
    detail: str | None = None


# ---- requests -------------------------------------------------------------------------


class HelloRequest(_Model):
    op: Literal["hello"] = "hello"
    id: int
    context: WorkerContext


class LoadRequest(_Model):
    op: Literal["load"] = "load"
    id: int
    model_path: str
    precision: str
    session: SessionSpec = Field(default_factory=SessionSpec)


class RunSample(_Model):
    sample_id: str
    inputs: dict[str, str]


class RunRequest(_Model):
    op: Literal["run"] = "run"
    id: int
    session_id: str
    samples: list[RunSample]
    output_dir: str
    output_names: list[str] | None = None


class BenchmarkRequest(_Model):
    op: Literal["benchmark"] = "benchmark"
    id: int
    session_id: str
    inputs: dict[str, str]
    warmup: int = 3
    iterations: int = 20


class UnloadRequest(_Model):
    op: Literal["unload"] = "unload"
    id: int
    session_id: str


class ShutdownRequest(_Model):
    op: Literal["shutdown"] = "shutdown"
    id: int


Request = Annotated[
    HelloRequest | LoadRequest | RunRequest | BenchmarkRequest | UnloadRequest | ShutdownRequest,
    Field(discriminator="op"),
]
REQUEST_ADAPTER: TypeAdapter[Request] = TypeAdapter(Request)


# ---- results --------------------------------------------------------------------------


class HelloResult(_Model):
    protocol_version: int
    worker: str
    runtime: str
    runtime_version: str
    host_version: str
    pid: int
    available_providers: list[str]
    devices: list[DeviceInfo] = Field(default_factory=list)
    context: WorkerContext


class LoadResult(_Model):
    session_id: str
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    provenance: Provenance
    optimized_model_saved: bool = False
    warnings: list[str] = Field(default_factory=list)


class RunResult(_Model):
    outputs: dict[str, dict[str, str]]
    latency_ms: dict[str, float]
    provenance: Provenance


class BenchmarkResult(_Model):
    iterations: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    min_ms: float
    provenance: Provenance


class EmptyResult(_Model):
    pass


class ErrorInfo(_Model):
    type: str
    message: str


class Response(_Model):
    id: int
    ok: bool
    result: dict[str, object] | None = None
    error: ErrorInfo | None = None
