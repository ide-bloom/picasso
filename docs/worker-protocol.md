# Worker protocol (version 1)

Workers are separate processes: `python -I run_worker.py` inside an engine environment, or `picasso-winml.exe`. The client writes one JSON request per line to the worker's stdin. The worker answers each one with one JSON line on stdout. Tensors never travel inside JSON; they are `.npy` files in the run's scratch directory. Diagnostics go to stderr, which the client saves to `scratch/worker-<engine>/worker-<engine>.log`.

The Python models live in [`src/picasso/engines/protocol.py`](../src/picasso/engines/protocol.py) and the C# records in [`winml/src/Picasso.WinML/Protocol.cs`](../winml/src/Picasso.WinML/Protocol.cs). The Python models reject unknown fields, so the C# records must emit exactly the fields the Python side declares.

## Requests

Every request has `op` and an integer `id`.

| op | Fields | Result |
|---|---|---|
| `hello` | `context: {engine, provider, device, driver_version}` | `protocol_version, worker, runtime, runtime_version, host_version, pid, available_providers, devices[], context` |
| `load` | `model_path, precision, session` | `session_id, inputs[], outputs[], provenance, optimized_model_saved, warnings[]` |
| `run` | `session_id, samples: [{sample_id, inputs: {name: npy_path}}], output_dir, output_names?` | `outputs: {sample_id: {name: npy_path}}, latency_ms: {sample_id: ms}, provenance` |
| `benchmark` | `session_id, inputs: {name: npy_path}, warmup=3, iterations=20` | `iterations, mean_ms, p50_ms, p90_ms, min_ms, provenance` |
| `unload` | `session_id` | `{}` |
| `shutdown` | | `{}`, then the worker exits |

`hello` must come first. The worker keeps the context and adds it to every later result.

`session` (`SessionSpec`):

```json
{
  "graph_optimization_level": "disable | basic | extended | all",
  "intra_op_num_threads": null,
  "deterministic_compute": true,
  "provider_options": {"device_type": "NPU"},
  "config_entries": {"session.disable_cpu_ep_fallback": "0"},
  "optimized_model_path": null
}
```

## Responses

```json
{"id": 4, "ok": true, "result": { ... }}
{"id": 4, "ok": false, "error": {"type": "WorkerFailure", "message": "unknown session 's9'"}}
```

A line that cannot be parsed gets `id: -1` and error type `InvalidRequest`. Errors never end the worker. Only `shutdown`, end of input or a crash does.

## Provenance

Every `load`, `run` and `benchmark` result carries:

```json
{
  "engine": "qnn", "provider": "QNNExecutionProvider", "device": "npu",
  "driver_version": "30.0.140.1000", "precision": "int8",
  "session_options": { ...SessionSpec... },
  "runtime": "onnxruntime", "runtime_version": "1.24.1",
  "effective_providers": ["QNNExecutionProvider", "CPUExecutionProvider"]
}
```

If the requested provider is not in the session's effective providers, `load` fails.

## Tensors

`.npy` format 1.0, C order, little-endian: `float32`, `float16`, `float64`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64` and `bool`. Output files are named `<index>_<sanitized tensor name>.npy` inside `<output_dir>/<sample_id>/`. The index prefix keeps names unique when two tensor names sanitize to the same string.

## Client behavior

- **Timeouts**: each request waits for at most the client timeout (default 600 s). A hung native call cannot be interrupted, so on timeout the client kills the process and raises `WorkerTimeoutError`. The pool starts a fresh worker on next use.
- **Crashes**: end of stdout raises `WorkerCrashedError`, with the tail of the worker's stderr.
- **Stray output**: the Python worker duplicates fd 1 for protocol messages and points fd 1 at stderr, so a native library printing to stdout cannot corrupt the stream.
- **Isolation**: one process per engine, each with its own interpreter, environment and scratch folder. Several workers can run at the same time.
