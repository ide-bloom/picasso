# Picasso

**Find where the same ONNX model decides differently on CPU, GPU and NPU, trace it to the responsible layers, and verify the fix.**

[![CI](https://github.com/ide-bloom/picasso/actions/workflows/ci.yml/badge.svg)](https://github.com/ide-bloom/picasso/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ide-bloom/picasso)](https://github.com/ide-bloom/picasso/releases)
[![PyPI](https://img.shields.io/pypi/v/picasso-ai)](https://pypi.org/project/picasso-ai/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Pablo Picasso's Cubism showed one subject from several viewpoints at once. Picasso shows one model through every chip at once, and where they disagree.

![Demo: an INT8 image classifier flips decisions, bisection points at one layer, and repair fixes it](docs/media/demo.gif)

The demo uses an image classifier whose INT8 variant flips about a third of its decisions. `picasso bisect` points at the layer that causes it (`planted_conv`), and `picasso repair` verifies the fix on held-out data: keep that layer in FP32. The recording is still a placeholder. [docs/media/README.md](docs/media/README.md) has the script to record it.

## Why Picasso exists

On Windows, one app can run one ONNX model on a CPU, on a GPU through DirectML, or on an NPU through a vendor execution provider (Qualcomm QNN, Intel OpenVINO, AMD Vitis AI). Windows ML picks and acquires execution providers automatically. The results are not guaranteed to match:

- *[Mind the Gap: Revealing Inconsistencies Across Heterogeneous AI Accelerators](https://arxiv.org/abs/2511.11601)* (2025) presents itself as the first empirical study of divergence across heterogeneous AI accelerators.
- *[Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators](https://arxiv.org/abs/2609.16085)* (2026) found that FP32 predictions agreed exactly across platforms, but INT8 predictions did not.
- Studies of learned codecs report NPU and GPU outputs that deviate from the CPU enough to break decoding. Examples: [cross-platform entropy decoding](https://arxiv.org/abs/2212.01330) and [MLVC](https://arxiv.org/abs/2606.28027).
- Testing frameworks such as [DeltaNN](https://arxiv.org/abs/2306.06208) and [OODTE](https://arxiv.org/abs/2505.01892) show how deployment choices change outputs.

Those are studies and research pipelines. Picasso is a tool you point at your own model and data to answer: *will my model decide differently on a customer's NPU, and why?*

## How it works

```mermaid
flowchart LR
    M[model.onnx + data] --> V[Variants<br/>FP32 · FP16 · INT8 QDQ<br/>optimization levels]
    V --> W1[CPU worker]
    V --> W2[DirectML worker]
    V --> W3[QNN / OpenVINO / Vitis AI workers]
    V --> W4[Windows ML worker]
    W1 & W2 & W3 & W4 --> A[audit<br/>agreement, Wilson CIs,<br/>per-class, nondeterminism]
    A --> F[flips<br/>natural + realistic<br/>perturbation search]
    A --> B[bisect<br/>accumulated vs local<br/>error per operator]
    B --> R[repair<br/>candidate fixes,<br/>held-out verification]
    A --> G[gate<br/>CI exit code +<br/>Markdown summary]
    A & F & B & R --> H[report<br/>offline HTML + JSON]
```

Each engine runs in its own worker process. Each ONNX Runtime package gets its own virtual environment, because provider packages overwrite each other. Workers exchange JSON control messages over stdin/stdout and pass tensors as `.npy` files. Every result records the engine, provider, device, driver version, precision and session options. See [docs/architecture.md](docs/architecture.md) and [docs/worker-protocol.md](docs/worker-protocol.md).

## Install

Requirements: Python 3.12+. Optional: the [.NET 10 SDK](https://dotnet.microsoft.com/download) to build the Windows ML worker.

```powershell
uv tool install picasso-ai        # or: pip install picasso-ai (after the first PyPI release)
picasso doctor
```

From source:

```powershell
git clone https://github.com/ide-bloom/picasso
cd picasso
uv sync
uv run picasso --help
```

The core package and the CPU engine run on Windows, Linux and macOS. The GPU and NPU engines need Windows 11 and the matching hardware and drivers.

## Quick start

```powershell
# A demo model with one deliberately badly quantized layer, plus 300 synthetic images.
uv run python scripts/make_demo.py demo

# 1. Run every precision on the CPU engine and measure agreement with CPU FP32.
picasso audit demo/classifier.onnx --data demo/images --task classification --name demo

# 2. Mine natural flips, then search for realistic perturbations that cause new ones.
picasso flips picasso-runs/demo --budget 200

# 3. Find the operator responsible for the INT8 divergence.
picasso bisect picasso-runs/demo --pair cpu-fp32:cpu-int8

# 4. Generate fixes, verify them on held-out data, and write the patched model.
picasso repair picasso-runs/demo

# 5. Build the offline HTML report.
picasso report picasso-runs/demo
```

On the demo, the INT8 variant flips about 35% of decisions. Bisection ranks `planted_conv` first by local error. Repair accepts `exclude-planted_conv` with a significant flip-rate reduction and writes `picasso-runs/demo/repair/best/model.onnx` plus `recipe.json`.

For real models, pass your preprocessing, for example ImageNet normalization:

```powershell
picasso audit resnet50.onnx --data ./val-images --task classification `
  --engines cpu,dml,qnn --precisions fp32,fp16,int8 `
  --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225 --class-names labels.txt
```

## CLI reference

| Command | What it does |
|---|---|
| `picasso engines [--install <engine>]` | Detect devices and providers, list engines, and create or update an isolated engine environment. `--install winml` builds the Windows ML worker. |
| `picasso audit <model> --data <dir> --task <type> [--engines ...] [--precisions ...] [--opt-levels ...] [--reference cpu-fp32]` | Run every engine × precision × optimization-level combination. Report agreement with the reference and pairwise, Wilson intervals, per-class breakdowns and a repeated-run nondeterminism check. |
| `picasso flips <run> [--search natural\|perturb] [--budget N] [--starts K] [--transforms ...] [--optimizer cmaes\|random]` | Rank natural flips by margin, then run a gradient-free search for realistic perturbations that flip decisions. |
| `picasso bisect <run> --pair <A>:<B> [--input <id>] [--threshold 0.01]` | Compare intermediate tensors and each operator's standalone error. Report the first divergent operator, the top contributors and fused regions. |
| `picasso repair <run> [--max-candidates N] [--target <config>] [--alpha 0.05] [--latency-budget 1.5]` | Generate fixes from the bisection evidence and verify them on the held-out split. Write the patched model, the recipe and the before/after metrics. |
| `picasso gate <model> --data <dir> --task <type> --max-flip-rate <pct> [--engines ...]` | CI mode. Exit 0 on pass, 1 on a flip-rate violation, 2 on errors. Writes a Markdown summary, also to `$GITHUB_STEP_SUMMARY`. |
| `picasso report <run>` | Build `report.html` (self-contained, offline) and `report.json`. |
| `picasso doctor` | Check Python, uv, devices, drivers, every engine and Windows ML. |

Data options shared by `audit` and `gate`:
- `--data-kind`, `--max-samples` (default 500), `--seed`, `--holdout` (audit only), `--input-name`.
- Images: `--image-size HxW`, `--layout`, `--channel-order`, `--scale`, `--mean`, `--std`.
- Audio: `--sample-rate`.
- Tabular: `--features`, `--label-column`.
- `--hook file.py:function` for your own preprocessing.

Task options:
- `--output-name`, `--top-k`, `--threshold`, `--atol`, `--rtol`, `--class-names` (audit only).

Engine options:
- `--provider-option engine:key=value` (repeatable), `--engines-dir`.

Supported tasks: `classification`, `binary`, `regression`, `detection`, `embedding` and `generic`. [docs/metrics.md](docs/metrics.md) gives every formula.

## Engines

| Engine | Provider | Device | How to get it |
|---|---|---|---|
| `cpu` | CPUExecutionProvider | CPU | Works out of the box. `picasso engines --install cpu` creates an isolated environment. |
| `dml` | DmlExecutionProvider | Any DirectX 12 GPU | `picasso engines --install dml` (onnxruntime-directml) |
| `qnn` | QNNExecutionProvider | Qualcomm Hexagon NPU | `picasso engines --install qnn` (onnxruntime-qnn) |
| `openvino` | OpenVINOExecutionProvider | Intel NPU (`--provider-option openvino:device_type=GPU` for the GPU) | `picasso engines --install openvino` (onnxruntime-openvino, x64) |
| `vitisai` | VitisAIExecutionProvider | AMD Ryzen AI NPU | Install AMD Ryzen AI Software, then set `PICASSO_VITISAI_PYTHON` to its `python.exe` |
| `winml-cpu`, `winml-gpu`, `winml-npu` | Chosen by Windows ML | CPU, GPU or NPU | From a Picasso checkout: `picasso engines --install winml` (needs the .NET 10 SDK). Or set `PICASSO_WINML_WORKER` to a release build. |

Every engine can run the FP32, FP16 (converted) and INT8 QDQ (statically quantized with a calibration set) variants, at every graph optimization level. [docs/engines.md](docs/engines.md) covers drivers, provider options and the Windows ML execution provider catalog.

## Interpreting results

- **Flip rate**: the share of samples where a config's decision differs from the reference, with a 95% Wilson interval. With few samples the interval is wide. Gate on its upper bound with `--use-upper-bound` when you need a guarantee.
- **Repeat-run flips**: decisions that change between two runs on the *same* engine. Divergence between engines only means something if this is zero, or much lower than the cross-engine flip rate.
- **Margin**: how close the reference decision was to the boundary. Flips at tiny margins are expected noise. Flips at large margins point to a real numerical problem.
- **Accumulated vs local error** (bisect): accumulated error is what the target computes for an operator after everything upstream. Local error is the error the operator adds alone when given the reference's exact inputs. The top local contributor is where to look. A node that only accumulates error is a victim of something upstream.
- **Fused regions**: tensors the provider fused away and so never materializes in its optimized graph. Picasso still measures them by exposing the tensors, but it reports them as fused, because exposing a tensor can change what the provider fuses.
- **Repair acceptance**: a candidate is accepted only when all of these hold:
  - a one-sided Fisher exact test shows a significant flip-rate reduction on the held-out split;
  - no other audited config of the same precision gets significantly worse;
  - latency stays within the budget.

## Limitations

- Models must be single-file ONNX models with tensor inputs and outputs. Sequence and map types, and external-data models, are not supported.
- Text-generation LLMs (autoregressive decoding, KV caches) are out of scope for v1.
- GPU and NPU results need the matching hardware and drivers. GitHub-hosted runners only provide the CPU engine and, where an adapter exists, DirectML through Windows ML.
- Bisection evaluates each operator standalone through `onnx.utils.Extractor`. Nodes with control-flow subgraphs (`If`, `Loop`) cannot be extracted and are reported as such.
- Vendor EPs that compile the whole graph (QNN, OpenVINO, Vitis AI) often cannot save an optimized model. When that happens, the fused-region observability is reported as unknown.
- The Windows ML execution provider catalog needs Windows 11 24H2 (build 26100) or later. On older builds, the Windows ML worker still runs the CPU and DirectML devices.

## FAQ

**Does Picasso need my training data?** No. Any representative inputs work. Labels are optional and only used for per-class breakdowns.

**Why not just compare outputs with `allclose`?** Small numeric differences rarely matter. Changed decisions do. Picasso measures decisions per task, ranks them by margin, and separates engine nondeterminism from cross-engine divergence.

**Are perturbation flips adversarial examples?** No. The transforms are bounded to what real capture pipelines produce: exposure, JPEG re-encoding, rescaling, small crops and shifts, sensor noise, gain, resampling, and measurement jitter. Each flip stores its exact parameters and noise seed, and replaying them reproduces the input bit for bit.

**Can I use my own preprocessing?** Yes. `--hook file.py:function` receives each file path and returns the model inputs.

## Roadmap

- Text-generation LLMs: token-level agreement for autoregressive decoding with KV caches. **Not implemented.**
- External-data (>2 GB) models.
- Per-channel activation calibration recipes and mixed INT8/INT16 QDQ candidates.
- More task adapters: segmentation (mask IoU) and ranking.
- Pre-built Windows ML worker downloads in `picasso engines --install winml`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The test suite builds tiny synthetic models with `onnx.helper` and runs offline on any OS.

## Security

See [SECURITY.md](SECURITY.md) to report a vulnerability.

## License

Apache-2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
