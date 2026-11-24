"""The engines Picasso knows how to drive, and the provider options repair may toggle."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field
from typing import Literal

WorkerKind = Literal["ort-python", "winml"]


@dataclass(frozen=True)
class TunableOption:
    """A provider option that repair may set, with why it can change numerics."""

    key: str
    value: str
    reason: str


@dataclass(frozen=True)
class EngineSpec:
    name: str
    kind: WorkerKind
    provider: str
    device: str
    description: str
    package: str | None = None
    provider_options: dict[str, str] = field(default_factory=dict)
    tunables: tuple[TunableOption, ...] = ()
    windows_only: bool = False
    archs: tuple[str, ...] = ("x64", "arm64")
    install_hint: str = ""


ENGINES: dict[str, EngineSpec] = {
    spec.name: spec
    for spec in (
        EngineSpec(
            name="cpu",
            kind="ort-python",
            provider="CPUExecutionProvider",
            device="cpu",
            package="onnxruntime",
            description="ONNX Runtime CPU execution provider",
        ),
        EngineSpec(
            name="dml",
            kind="ort-python",
            provider="DmlExecutionProvider",
            device="gpu",
            package="onnxruntime-directml",
            description="ONNX Runtime DirectML (any DirectX 12 GPU)",
            windows_only=True,
            tunables=(
                TunableOption(
                    "disable_metacommands",
                    "true",
                    "Metacommands are vendor-optimized kernels that may use reduced precision.",
                ),
            ),
        ),
        EngineSpec(
            name="qnn",
            kind="ort-python",
            provider="QNNExecutionProvider",
            device="npu",
            package="onnxruntime-qnn",
            description="ONNX Runtime QNN on the Qualcomm Hexagon NPU",
            provider_options={"backend_path": "QnnHtp.dll"},
            windows_only=True,
            tunables=(
                TunableOption(
                    "enable_htp_fp16_precision",
                    "0",
                    "FP32 graphs run in FP16 on the HTP by default; 0 requests FP32 accumulation.",
                ),
                TunableOption(
                    "htp_graph_finalization_optimization_mode",
                    "0",
                    "Lower finalization optimization keeps the graph closer to the ONNX model.",
                ),
            ),
        ),
        EngineSpec(
            name="openvino",
            kind="ort-python",
            provider="OpenVINOExecutionProvider",
            device="npu",
            package="onnxruntime-openvino",
            description="ONNX Runtime OpenVINO on an Intel NPU (device_type configurable)",
            provider_options={"device_type": "NPU"},
            archs=("x64",),
            tunables=(
                TunableOption(
                    "precision",
                    "ACCURACY",
                    "ACCURACY keeps the model's original precision instead of the device default.",
                ),
                TunableOption(
                    "enable_qdq_optimizer",
                    "False",
                    "The QDQ optimizer rewrites quantized regions for the NPU.",
                ),
            ),
        ),
        EngineSpec(
            name="vitisai",
            kind="ort-python",
            provider="VitisAIExecutionProvider",
            device="npu",
            package=None,
            description="ONNX Runtime Vitis AI on an AMD Ryzen AI NPU",
            windows_only=True,
            archs=("x64",),
            install_hint=(
                "Vitis AI is not on PyPI. Install AMD Ryzen AI Software and set "
                "PICASSO_VITISAI_PYTHON to the python.exe of its environment."
            ),
        ),
        EngineSpec(
            name="winml-cpu",
            kind="winml",
            provider="CPUExecutionProvider",
            device="cpu",
            description="Windows ML, CPU device",
            windows_only=True,
        ),
        EngineSpec(
            name="winml-gpu",
            kind="winml",
            provider="DmlExecutionProvider",
            device="gpu",
            description="Windows ML, GPU device (DirectML)",
            windows_only=True,
        ),
        EngineSpec(
            name="winml-npu",
            kind="winml",
            provider="auto",
            device="npu",
            description="Windows ML, NPU device via an execution provider from the catalog",
            windows_only=True,
        ),
    )
}


def get_engine(name: str) -> EngineSpec:
    try:
        return ENGINES[name]
    except KeyError:
        known = ", ".join(ENGINES)
        raise KeyError(f"unknown engine {name!r} (known: {known})") from None


def host_arch() -> str:
    machine = platform.machine().lower()
    return "arm64" if machine in {"arm64", "aarch64"} else "x64"


def platform_supported(spec: EngineSpec) -> tuple[bool, str]:
    if spec.windows_only and sys.platform != "win32":
        return False, "requires Windows"
    arch = host_arch()
    if arch not in spec.archs:
        return False, f"not available on {arch}"
    return True, ""
