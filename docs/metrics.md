# Metrics and thresholds

Notation: for sample *i*, *r* is the reference output and *c* is the candidate output. Single-sample outputs are flattened (batch size 1). *n* is the number of samples.

## Rates and confidence intervals

Every rate *k/n* (flip rate, agreement, crossing rate, and so on) comes with a 95% **Wilson score interval**:

$$
\hat p = k/n,\quad
\text{center} = \frac{\hat p + z^2/(2n)}{1 + z^2/n},\quad
\text{half} = \frac{z\sqrt{\hat p(1-\hat p)/n + z^2/(4n^2)}}{1 + z^2/n}
$$

The interval is [center − half, center + half], clipped to [0, 1]. The low bound is exactly 0 when *k* = 0 and the high bound is exactly 1 when *k* = *n*. *z* = 1.959964. Wilson is used instead of the normal approximation because flip rates are usually near zero, where the normal interval collapses to [0, 0].

**Flip rate** = (number of samples where the task's flip predicate holds) / *n*. **Agreement** = 1 − flip rate. The pairwise agreement matrix holds the agreement for every pair of successful configs.

**Per-group breakdown**: the flip rate per group, where the group is the sample's label if there is one (image, audio or NumPy sub-folder; tabular `--label-column`), otherwise the reference decision. Regression without labels uses reference-value quartile buckets. Embedding and generic tasks use `all`.

**Nondeterminism**: the engine's first config runs twice (`--nondeterminism engine`, the default; use `all` for every config or `off` to skip). The two runs are compared with the task adapter (repeat-run flips), and the largest elementwise difference is reported as `nondeterminism_max_abs = max |run₁ − run₂|`.

## Classification

- Probabilities: *p* = softmax(*y*), unless `--softmax never`, or `auto` decides *y* already holds probabilities (all values in [0, 1] and |Σ*y* − 1| < 0.02). Softmax is monotonic, so this choice never changes a decision.
- **Flip**: argmax *p_r* ≠ argmax *p_c*.
- **top1_agreement**: the share of samples with equal argmax (= 1 − flip rate).
- **topK_set_agreement**: the share of samples where the top-K index sets are equal (order ignored). K = `--top-k`, default 5.
- **ref_top1_in_topK**: the share of samples where the reference's top-1 class is in the candidate's top-K.
- **mean_max_abs_prob_diff**: mean over *i* of max |*p_r* − *p_c*|. **max_abs_prob_diff**: the largest of those values.
- **Margin**: *p_r*⁽¹⁾ − *p_r*⁽²⁾ (top-1 minus top-2 reference probability).
- **Disagreement** (minimized by perturbation search): with *j* = argmax *p_r*, *s* = *p_c*[*j*] − max_{k≠j} *p_c*[*k*]. A flip is exactly *s* ≤ 0, with ties resolved by argmax.

## Binary / threshold

- Score: the single output value, or index 1 of a two-value output. Threshold *t* = `--threshold`, default 0.5. Decision: positive when score ≥ *t*.
- **Flip (crossing)**: (*s_r* ≥ *t*) ≠ (*s_c* ≥ *t*). The crossing rate is the flip rate.
- **mean_abs_score_diff** and **max_abs_score_diff**: the mean and max of |*s_r* − *s_c*|.
- **Margin**: |*s_r* − *t*|.
- **Disagreement**: *s_c* − *t* when the reference is positive, *t* − *s_c* otherwise. A flip is exactly a value ≤ 0.

## Regression

- Tolerance (elementwise): |*c* − *r*| ≤ atol + rtol·|*r*|, with `--atol` (default 1e-3) and `--rtol` (default 1e-2).
- **Flip (tolerance exceedance)**: any element exceeds the tolerance, or the shapes differ.
- **mean_abs_error** and **max_abs_error**: the mean and max of |*c* − *r*| over all elements and samples.
- **mean_rel_error** and **max_rel_error**: the same for |*c* − *r*| / (|*r*| + 1e-12).
- **Margin**: none (∞). Perturbation search starts from the first samples in run order.
- **Disagreement**: min over elements of (atol + rtol·|*r*| − |*c* − *r*|).

## Object detection

- Outputs: one `[N, 6]` tensor (x1, y1, x2, y2, score, class), or three tensors whose names contain `box`, `score` and `class`/`label`.
- Detections are kept when score ≥ `score_threshold` (default 0.25).
- **IoU** = area(A ∩ B) / area(A ∪ B).
- **Matching**: greedy, in descending reference-score order. Each reference box matches the unused candidate box of the same class with the highest IoU ≥ `iou_threshold` (default 0.5).
- **Flip**: any unmatched reference box or unmatched candidate box.
- **unmatched_box_rate**: (unmatched reference + unmatched candidate boxes) / (all kept boxes), as a Wilson rate.
- **mean_matched_iou**: mean IoU over matched pairs.
- **map_vs_reference**: mAP@`iou_threshold` of the candidate, with the reference's kept boxes as ground truth.
  - Per class, candidate detections are sorted by score and marked as true positives greedily.
  - AP is the area under the monotone precision envelope (all-point interpolation).
  - mAP averages AP over the classes present in the reference.
- **map_difference** = 1 − map_vs_reference. This is the mAP lost against the reference; it needs no ground-truth labels.
- **Margin**: min |score − score_threshold| over the reference's raw detections.
- **Disagreement**: −(number of unmatched boxes) when there is a flip. Otherwise the smallest of (IoU − iou_threshold) over matched pairs and |score − score_threshold| over kept boxes.

## Embeddings

- **Cosine similarity**: cos(*r*, *c*) = *r*·*c* / (‖*r*‖‖*c*‖).
- **Neighbor ranks**: within the dataset, each sample's other samples ordered by descending cosine similarity, computed separately for the reference and candidate embedding sets.
- **Flip**: cos(*r*, *c*) < `cosine_threshold` (default 0.99), or (when *n* ≥ 3) the nearest neighbor differs.
- **mean_cosine** and **min_cosine**.
- **nn1_agreement**: the share of samples with the same nearest neighbor (Wilson rate).
- **neighbor_overlap_at_k**: mean |top-k_ref ∩ top-k_cand| / k, with k = min(`neighbors`, *n* − 1), default 5.
- **Disagreement**: cos(*r*, *c*) − cosine_threshold.

## Generic tensors

- **Flip**: any output tensor exceeds the regression tolerance above.
- **max_abs_error** and **mean_abs_error**: the max over samples of max |*c* − *r*|, and the mean over samples of mean |*c* − *r*|.
- **max_rel_error**: the max of |*c* − *r*| / (|*r*| + 1e-12).
- **ULP distance**: both values are cast to float32. Each IEEE bit pattern *b* maps to a monotonic integer *o*(*b*) = *b* when *b* ≥ 0, else −(*b* & 0x7FFFFFFF), and ULP = |*o*(*r*) − *o*(*c*)|. This makes +0 and −0 zero ULPs apart. **max_ulp** is the max over samples. **median_max_ulp** is the median over samples of each sample's max ULP.

## Bisection

- **Relative L2 error**: rel(*a*, *b*) = ‖*b* − *a*‖₂ / max(‖*a*‖₂, 1e-12), computed in float64. *a* is the reference tensor.
- **Accumulated error** of node *N*: rel(reference output of *N*, target output of *N*), with both full models run on the same input.
- **Local error** of node *N*: rel(reference output of *N*, output of *N*'s standalone subgraph on the target engine). The subgraph is fed the reference's exact inputs to *N*. For a QDQ model, the subgraph includes the QuantizeLinear/DequantizeLinear pairs on *N*'s inputs, so the quantization of an operator's inputs counts toward that operator.
- **Cosine** between the two accumulated tensors and **max_abs** = max |*b* − *a*| are reported too.
- **First operator above threshold**: the first node in topological order with accumulated error > `--threshold` (default 0.01).
- **Top contributors**: nodes sorted by descending local error (5 shown).

## Repair

- **Before/after flip rates** are measured on the holdout split against the unchanged reference outputs.
- **p-value**: a one-sided Fisher exact test on the table [[*k*_after, *n* − *k*_after], [*k*_before, *n* − *k*_before]], with alternative "after has lower odds of flipping".
- **Accepted** when all of these hold:
  - *k*_after < *k*_before and p < `--alpha` (default 0.05);
  - no other audited config of the same precision gets significantly worse after applying the same recipe (one-sided Fisher test, alternative "greater", p < alpha);
  - the latency ratio is at most `--latency-budget` (default 1.5).
- **Latency ratio** = mean candidate latency / mean unrepaired latency on the target engine. Both are measured with the worker's `benchmark` operation (3 warm-up runs, 20 timed runs, first holdout sample).
- **relative_reduction** = (rate_before − rate_after) / rate_before.
- **Best**: among accepted candidates, the lowest after-flip rate, then the lowest latency ratio.

## Gate

- Each non-reference config's flip rate (or its Wilson upper bound with `--use-upper-bound`) is compared with `--max-flip-rate`. The limit is given in percent, so `1` means 1%.
- Exit codes:
  - `0`: every config is within the limit.
  - `1`: at least one config exceeds it.
  - `2`: a config failed or was skipped (unless `--allow-missing`), or nothing was evaluated.
