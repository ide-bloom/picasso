# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-11-24

### Added

- `picasso audit`: deterministic sampling, FP32/FP16/INT8 QDQ and graph-optimization-level variants, agreement with the reference and pairwise, Wilson intervals, per-class breakdowns, a repeated-run nondeterminism check, and environment and driver capture.
- Task adapters for classification, binary decisions, regression, object detection, embeddings and generic tensors.
- Data loaders for image folders, WAV audio, NumPy `.npy`/`.npz`, CSV/Parquet tables, and Python preprocessing hooks.
- Engines: ONNX Runtime CPU, DirectML, QNN, OpenVINO and Vitis AI, each in an isolated environment, plus a C# Windows ML worker (`picasso-winml.exe`) using the execution provider catalog.
- A worker protocol: JSON over stdin/stdout, tensors as `.npy` files, provenance on every result.
- `picasso flips`: natural flips ranked by margin, and CMA-ES or random perturbation search over realistic image, audio, tabular and tensor transforms, with exact replay.
- `picasso bisect`: accumulated and per-operator local error, the first divergent operator, top contributors, quantization parameters and fused regions.
- `picasso repair`: candidate fixes (node and op-type exclusion, calibration method, per-channel, symmetry, optimization level, provider options) verified on held-out data with Fisher exact tests, regression checks and a latency budget.
- `picasso gate` and a composite GitHub Action, with a Markdown job summary and an uploaded report.
- A self-contained offline HTML report and a JSON report.
- `picasso engines` and `picasso doctor`.

[Unreleased]: https://github.com/ide-bloom/picasso/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ide-bloom/picasso/releases/tag/v0.1.0
