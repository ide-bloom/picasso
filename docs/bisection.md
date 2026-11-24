# Bisection

`picasso bisect <run> --pair <A>:<B> [--input <id>]` finds where config B's outputs start to diverge from config A's inside the model. A is usually the reference.

## Choosing the input

Without `--input`, Picasso uses the flipped sample with the smallest reference margin, or, if nothing flips, the sample with the largest output difference.

## Steps

1. **Split points.** Each node of A's graph with a floating-point output is a candidate. Nodes are matched to B's graph **by node name**. Quantizers and converters keep node names but rewire tensors. A Relu folded into the next QuantizeLinear disappears, and the preceding Conv takes over its output name. Matching by name compares each node's own output on both sides. Nodes that B removed or replaced are listed as *not comparable* rather than blamed for a neighbour's error.
2. **Accumulated error.** A's model runs on engine A with every node output exposed as a graph output, and B's model runs on engine B with the matched outputs exposed. For each node, Picasso computes the relative L2 error, cosine and max-abs difference.
3. **Local error.** For each comparable node, `onnx.utils.Extractor` cuts B's graph from the node's activation inputs to its output. The subgraph runs on engine B, fed with A's exact input values (cast to the subgraph's input types). For QDQ models the subgraph includes the Q/DQ pairs on the node's inputs, so an operator owns the quantization of its inputs. Ranking nodes by local error separates the operator that *introduces* error from the downstream operators that only *carry* it.
4. **Fused regions.** B's variant is loaded once more with `optimized_model_filepath`, and the provider's optimized graph is inspected. A matched output missing from that graph was fused away. Consecutive fused nodes are grouped into a *fused region*, which ends at the next observable tensor. These tensors are still measured in step 2 by exposing them, but the report flags them because exposing a tensor stops the provider from fusing it. Providers that compile the whole graph often cannot save it. In that case observability is reported as `unknown`.
5. **Quantization parameters.** For each node, the scales and zero points of the DequantizeLinear nodes feeding it and of the QuantizeLinear nodes after it are reported.

## Output

`bisect/<A>__<B>__<sample>.json` holds:
- every node's accumulated and local error, cosine, max-abs, observability, fused region, quantization parameters and notes;
- the **first operator above the threshold** (`--threshold`, default 0.01, by accumulated error);
- the **top local contributors**.

The report draws a divergence-over-depth plot: accumulated error as a line, local error as markers, fused regions shaded, threshold dashed.

`--max-nodes` (default 200) caps the number of standalone evaluations. Above the cap, Picasso keeps an even spread across depth plus the nodes with the largest accumulated error.
