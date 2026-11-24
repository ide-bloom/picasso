# Engines

| Engine | Worker | Package | Provider | Default provider options |
|---|---|---|---|---|
| `cpu` | Python | `onnxruntime` | CPUExecutionProvider | |
| `dml` | Python | `onnxruntime-directml` | DmlExecutionProvider | |
| `qnn` | Python | `onnxruntime-qnn` | QNNExecutionProvider | `backend_path=QnnHtp.dll` |
| `openvino` | Python | `onnxruntime-openvino` | OpenVINOExecutionProvider | `device_type=NPU` |
| `vitisai` | Python | AMD Ryzen AI Software | VitisAIExecutionProvider | |
| `winml-cpu` / `winml-gpu` / `winml-npu` | C# | Windows App SDK (`Microsoft.WindowsAppSDK.ML`) | chosen from Windows ML's EP devices | |

## Isolated environments

ONNX Runtime provider packages all install the same `onnxruntime` Python module and overwrite each other. So `picasso engines --install <engine>` creates `.engines/<engine>/`, a virtual environment holding only `numpy`, `pydantic` and that one package. It uses `uv` when available and falls back to `venv` + `pip`. Pass `--version` to pin the package version. Set `PICASSO_ENGINES_DIR` to move the folder.

The worker runs as `python -I <staged worker>`. `-I` ignores `PYTHONPATH` and user site-packages, and only the protocol and worker modules are copied next to the bootstrap script. Nothing from the host environment leaks in.

Until `cpu` has an isolated environment, the CPU engine uses the host interpreter, which already has `onnxruntime` because the core needs it for quantization.

Vitis AI is not on PyPI. Install AMD Ryzen AI Software and set `PICASSO_VITISAI_PYTHON` to the `python.exe` of its environment.

## Provider options

Override or add options with `--provider-option engine:key=value` on `audit` and `gate` (repeatable), for example `--provider-option openvino:device_type=GPU`. The options are stored in each config and echoed in every result's provenance. Repair may try these documented options as candidates:

| Engine | Option | Value tried | Why it can change numerics |
|---|---|---|---|
| `dml` | `disable_metacommands` | `true` | Metacommands are vendor-optimized kernels that may use reduced precision. |
| `qnn` | `enable_htp_fp16_precision` | `0` | The HTP runs FP32 graphs in FP16 by default. |
| `qnn` | `htp_graph_finalization_optimization_mode` | `0` | Less finalization optimization keeps the graph closer to the ONNX model. |
| `openvino` | `precision` | `ACCURACY` | Keeps the model's own precision instead of the device default. |
| `openvino` | `enable_qdq_optimizer` | `False` | The QDQ optimizer rewrites quantized regions for the NPU. |

CPU fallback stays enabled: nodes a provider cannot run fall back to the CPU provider, as they would in a shipped app. Each result records the session's effective providers (`effective_providers`). If the requested provider is missing from the session, the load fails, so Picasso never silently measures the CPU under an NPU label.

## Windows ML

The C# worker (`winml/src/Picasso.WinML`) references only `Microsoft.WindowsAppSDK.ML`, in self-contained mode, so it needs no separately installed Windows App Runtime. At startup it:

1. Calls `ExecutionProviderCatalog.GetDefault()` and `RegisterCertifiedAsync()` to register execution providers that are already installed. With `--ensure-providers` or `PICASSO_WINML_ENSURE_PROVIDERS=1`, it calls `EnsureAndRegisterCertifiedAsync()` instead, which downloads certified providers from Windows Update.
2. Lists `OrtEnv.Instance().GetEpDevices()` and reports each device's EP name, hardware type and vendor in `hello`.
3. On `load`, picks the EP device for the engine's device (`cpu`, `gpu` or `npu`; DirectML is preferred for GPU), then calls `SessionOptions.AppendExecutionProvider(env, [device], options)`. Microsoft's software adapters (WARP and the Basic Render Driver, PCI vendor 0x1414) do not count as a GPU unless `PICASSO_WINML_ALLOW_SOFTWARE_GPU=1` is set. They are not the hardware you want to compare against, and they are all most virtual machines expose.

The catalog needs Windows 11 24H2 (build 26100) or later. On older builds the worker records the catalog error in `host_version`, and the CPU and DirectML devices keep working.

Build it with `picasso engines --install winml` (runs `dotnet publish` for the host architecture into `.engines/winml/`), or set `PICASSO_WINML_WORKER` to a prebuilt `picasso-winml.exe`. Release assets include x64 and Arm64 builds.

## Drivers

`picasso doctor` and every run record the GPU and NPU driver versions (from `Win32_VideoController` and `Win32_PnPSignedDriver`), the OS build and display version, and each engine's runtime version. Results from different driver versions are not comparable. Re-audit after a driver update.
