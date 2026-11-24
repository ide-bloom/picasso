# Architecture

Picasso is a Python core that drives one **worker process per engine**. The core never runs inference itself. It only uses the CPU `onnxruntime` package for INT8 quantization and FP16 conversion.

```
src/picasso/
  engines/    registry.py (engines, provider options), envs.py (one venv per ORT package),
              client.py (worker launch, protocol client, pool), protocol.py (pydantic messages)
  workers/    ort_worker.py: the Python ONNX Runtime worker
  data/       config.py, loaders.py (images, WAV, NumPy, CSV/Parquet, hooks),
              sampling.py (deterministic sampling, dev/holdout split), transforms.py
  adapters/   classification, binary, regression, detection, embedding, generic
  variants/   recipe.py (hashable variant recipes), build.py (FP16, INT8 QDQ, exclusions)
  flips/      search.py (natural flips, perturbation search, replay), optimizers.py (CMA-ES, random)
  bisect/     graph.py (types, exposure, extraction, quant params), localize.py (bisection)
  repair/     candidates.py (fix generation), verify.py (held-out verification)
  gate/       gate.py (exit codes, Markdown summary)
  report/     html.py, plots.py (matplotlib SVG), templates/report.html.j2
  audit.py    plans configs, prepares runs, executes and compares
  environment.py  OS build, CPU, GPU/NPU devices and driver versions
  model.py    model input/output signatures
  stats.py    Wilson intervals and Fisher exact tests
  execution.py  builds variants and manages sessions for one command
  run.py      run directory layout and persistence
  cli.py      Typer CLI
winml/        C# 14 / .NET 10 Windows ML worker (picasso-winml.exe) and its tests
action/       composite GitHub Action wrapping `picasso gate`
```

## Configs

A **config** is one engine + model variant + session options, identified as `<engine>-<precision>[-opt<level>]`, for example `cpu-fp32`, `dml-int8` or `qnn-fp16-optbasic`. The reference config (default `cpu-fp32`) is always run first.

## Run directory

Each `audit` (or `gate`) creates `picasso-runs/<timestamp>-<model>/`:

| Path | Contents |
|---|---|
| `run.json` | Manifest: task and data config, seed, configs, samples (key, id, label, split, source), environment |
| `model.onnx` | A copy of the audited model |
| `inputs/<key>/` | Preprocessed input tensors (`.npy`) |
| `variants/` | Built variants, named `<precision>-<recipe hash>-<model hash>.onnx` |
| `outputs/<config>/r<repeat>/` | Output tensors per sample; `r1` holds the nondeterminism repeat |
| `audit.json`, `flips.json`, `bisect/*.json`, `repair.json`, `gate.json` | Step results |
| `repair/<candidate>/`, `repair/best/` | Patched models and `recipe.json` |
| `report.html`, `report.json` | Reports |
| `scratch/` | Worker logs and temporary tensors |

Every later command (`flips`, `bisect`, `repair`, `report`) reads the run directory, so the steps can run on different days and stay reproducible.

## Determinism

- Sampling uses `numpy.random.default_rng(seed)` over items sorted by id.
- The dev/holdout split comes from a SHA-256 hash of `seed:id`, so an item's split never depends on which other items exist.
- Calibration subsets, perturbation optimizers and transform noise all use seeds derived from the run seed with `derive_seed(seed, ...)`. These seeds are stored with the results.
- INT8 calibration only uses the dev split. Repair verification only uses the holdout split.
