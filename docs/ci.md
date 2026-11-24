# CI

## `picasso gate`

```powershell
picasso gate model.onnx --data ./samples --task classification --max-flip-rate 1 `
  --engines cpu --precisions fp32,fp16,int8 --summary gate-summary.md
```

- Runs a full audit, then compares each non-reference config's flip rate with the limit (in percent). `--use-upper-bound` gates on the upper 95% Wilson bound instead of the point estimate.
- Exit codes: `0` pass, `1` violation, `2` error. An engine that is unavailable or failed counts as an error unless you pass `--allow-missing`.
- Writes a Markdown table to `--summary` and appends it to `$GITHUB_STEP_SUMMARY` when that variable is set.
- Builds `report.html` in the run directory unless you pass `--no-report`. `gate.json` holds the verdict.

## GitHub Action

The composite action in [`action/`](../action/action.yml) installs Picasso, runs `picasso gate`, and uploads `report.html`, `report.json`, `gate.json`, `audit.json`, `run.json` and `summary.md` as an artifact, even when the gate fails.

```yaml
jobs:
  picasso:
    runs-on: windows-latest   # ubuntu-latest works too for the CPU engine
    steps:
      - uses: actions/checkout@v7
      - uses: ide-bloom/picasso/action@v0.1.0
        with:
          model: models/classifier.onnx
          data: tests/data/images
          task: classification
          max-flip-rate: "1"
          precisions: fp32,fp16,int8
          extra-args: --mean 0.485,0.456,0.406 --std 0.229,0.224,0.225
```

Pin the action to a commit SHA in your workflows, as Picasso's own workflows do.

| Input | Default | Meaning |
|---|---|---|
| `model`, `data`, `task`, `max-flip-rate` | required | As for `picasso gate` |
| `engines` | `cpu` | Comma-separated engines |
| `precisions` | `fp32,fp16,int8` | Precision variants |
| `extra-args` | | Extra `picasso gate` options |
| `python-version` | `3.12` | |
| `package` | `picasso-ai` | pip requirement to install (a version pin, a path or a git URL) |
| `artifact-name` | `picasso-report` | Name of the uploaded artifact |

Outputs: `exit-code` and `report-dir`.

GitHub-hosted runners have no NPU, and no GPU that ONNX Runtime DirectML can rely on, so they run the CPU engine with every precision and optimization-level variant.

## Full engine set on a self-hosted runner

To gate on the real GPU and NPU paths, register a [self-hosted runner](https://docs.github.com/actions/hosting-your-own-runners) on a Windows 11 machine with the hardware. Examples: a Copilot+ PC with a Snapdragon X (QNN), Intel Core Ultra (OpenVINO NPU) or AMD Ryzen AI (Vitis AI) processor, or any DirectX 12 GPU for DirectML.

1. Install current GPU and NPU drivers, Python 3.12+, `uv`, and the .NET 10 SDK (for Windows ML).
2. Create the engine environments once, in a folder that persists between jobs:

   ```powershell
   $env:PICASSO_ENGINES_DIR = "C:\picasso-engines"
   picasso engines --install dml
   picasso engines --install qnn          # Snapdragon
   picasso engines --install openvino     # Intel
   picasso engines --install winml --winml-source .\winml   # from a Picasso checkout
   picasso doctor
   ```

   For Vitis AI, install Ryzen AI Software and set `PICASSO_VITISAI_PYTHON`.
3. Give the runner a label such as `npu` and point a job at it:

   ```yaml
   jobs:
     picasso-npu:
       runs-on: [self-hosted, windows, npu]
       env:
         PICASSO_ENGINES_DIR: C:\picasso-engines
       steps:
         - uses: actions/checkout@v7
         - uses: ide-bloom/picasso/action@v0.1.0
           with:
             model: models/classifier.onnx
             data: tests/data/images
             task: classification
             max-flip-rate: "1"
             engines: cpu,dml,qnn,winml-npu
   ```

Every result records driver versions. Driver updates on the runner can change the results, so keep the drivers pinned, or re-baseline after updating.

## Picasso's own workflows

- `ci.yml` runs on every push and pull request:
  - on `windows-latest`, `windows-11-arm` and `ubuntu-latest`: ruff, ruff format, mypy --strict, pytest (including the isolated-environment test and, on Windows, the Windows ML worker tests) and pip-audit;
  - the .NET worker build on all three, with tests on Windows;
  - the action self-test, which must pass on FP16 and fail on the planted INT8 layer;
  - CodeQL for Python and C#.
- `release.yml` runs on `v*` tags:
  - builds the wheel and sdist, and the Windows ML worker for x64 and Arm64;
  - writes `SHA256SUMS` and attests build provenance;
  - creates a GitHub Release whose notes come from the matching CHANGELOG section;
  - publishes to PyPI through trusted publishing, only when the repository variable `PYPI_TRUSTED_PUBLISHING` is `true`.
- Every action is pinned by commit SHA. Dependabot updates pip, NuGet and GitHub Actions dependencies weekly.
