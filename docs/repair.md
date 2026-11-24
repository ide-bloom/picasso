# Repair

`picasso repair <run> [--target <config>] [--max-candidates N]` turns bisection evidence into candidate fixes and verifies each one.

The target defaults to the config with the highest flip rate. If no bisection exists for `reference:target`, one runs first.

## Candidates

They are generated in this order (most evidence-backed first) and truncated to `--max-candidates` (default 8):

| Kind | Applies to | Candidate |
|---|---|---|
| `exclude_nodes` | INT8 | Keep each top local contributor (local error above the bisection threshold, up to 3) in FP32, then all of them together. |
| `exclude_op_types` | INT8 | Keep sensitive operators present in the model in FP32: Softmax, LogSoftmax, LayerNormalization, Exp, Log, Pow, Sqrt, Reciprocal, Div, ReduceMean, InstanceNormalization. |
| `calibration` | INT8 | Switch the calibration method (MinMax, Entropy, Percentile 99.999). Toggle per-channel weight quantization. |
| `symmetry` | INT8 | Toggle symmetric activations (symmetric uses signed INT8, asymmetric uses UINT8 with a zero point). |
| `exclude_nodes` / `exclude_op_types` | FP16 | Keep the top contributors, or the sensitive operators, in FP32 (`node_block_list` / `op_block_list`). |
| `optimization_level` | all | Graph optimization level `disable` or `basic` instead of the current one. |
| `provider_option` | per engine | The documented options in [engines.md](engines.md#provider-options). |

### What "exclude from quantization" means

ONNX Runtime's `nodes_to_exclude` only stops the quantizer from quantizing the node itself. If the producer of its input is quantized, the input still passes through QuantizeLinear → DequantizeLinear, and the node effectively computes on 8-bit values. After quantizing, Picasso rewires each excluded node's activation inputs to the FP32 tensor before the QuantizeLinear and drops nodes left without consumers. Weights keep their DequantizeLinear. So exclusion really means "this operator sees FP32 activations".

## Verification

Each candidate variant is calibrated on the **dev** split and evaluated on the **held-out** split (`--holdout` at audit time, default 30%), against the unchanged reference outputs:

- **Flip-rate reduction**: a one-sided Fisher exact test of before vs after (p < `--alpha`, default 0.05), and *k*_after < *k*_before.
- **No regressions elsewhere**: recipe changes are also applied to every other audited config with the same precision. The candidate is rejected if any of them gets significantly worse.
- **Latency**: the worker's `benchmark` (3 warm-up runs, 20 timed runs) on the target engine. The ratio to the unrepaired variant must be at most `--latency-budget` (default 1.5).

## Output

- `repair/<candidate>/model.onnx` and `recipe.json`: the exact candidate config. That is the variant recipe (precision, calibration method, per-channel, symmetry, excluded nodes and op types), plus the optimization level and provider options to use at deployment.
- `repair/best/`: the accepted candidate with the lowest after-flip rate (latency breaks ties).
- `repair.json`: before/after Wilson rates, p-values, other-config checks, latencies, the decision and its reasons for every candidate.
