# Flip search

`picasso flips <run>` works in two stages.

## 1. Natural flips

These are dataset inputs where a config's decision differs from the reference. They are ranked by the reference's **margin**: the top-1 minus top-2 probability for classification, or the distance to the threshold for binary decisions (see [metrics.md](metrics.md)). Flips at large margins are the most worrying: the reference was confident, and the engine still disagreed.

Decisions that change between two runs of the same engine are listed separately as *repeat-run nondeterminism*. They are not caused by the engine choice.

## 2. Perturbation search (`--search perturb`, the default)

For each target config (`--targets`, default every successful non-reference config), Picasso takes the `--starts` samples (default 5) that do **not** already flip and have the smallest reference margins. It then searches for a realistic perturbation that makes the reference and the target disagree.

### Transforms

Each transform is bounded to changes a capture pipeline really produces. The identity values are exact no-ops.

| Data | Transform | Parameters (range, identity) |
|---|---|---|
| Images | `brightness` | factor 0.8–1.2 (1.0) |
| | `contrast` | factor 0.8–1.2 (1.0) |
| | `gamma` | gamma 0.8–1.25 (1.0) |
| | `jpeg` | quality 30–100 (100 = not re-encoded) |
| | `resize` | scale 0.5–1.0 (1.0): downscale and upscale back; method nearest/bilinear/bicubic/lanczos |
| | `crop` | fraction 0–0.1 (0): central crop resized back |
| | `shift` | dx, dy −5%…+5% (0): edge-replicated reframing |
| | `noise` | sigma 0–0.03 (0): sensor noise, std = √(σ²·x + (σ/2)²) |
| Audio | `gain` | dB −6…+6 (0), clipped to [−1, 1] |
| | `resample` | factor 0.9–1.1 (1.0): resample to rate × factor and back |
| | `noise` | level 0–0.05 (0) × signal RMS |
| Tabular | `jitter` | one value per feature in [−1, 1] (0) × 5% of the observed range, clipped to the observed min/max |
| NumPy / hook | `noise` | level 0–0.02 (0) × tensor std |
| | `scale` | factor 0.95–1.05 (1.0) |

Choose a subset with `--transforms brightness,jpeg,noise`. Transforms apply in the listed order, to the *raw* item (decoded image, audio clip or feature row), and the run's normal preprocessing then turns the result into model inputs.

### Optimizer

NPU engines expose no gradients, so the search is gradient-free. It works in the unit hypercube of transform parameters, starting from the identity:

- `--optimizer cmaes` (default): a (μ/μ_w, λ)-CMA-ES with box clipping. λ = 4 + ⌊3 ln d⌋, σ₀ = 0.2.
- `--optimizer random`: uniform samples in a box around the identity that widens by 1.5× per generation.

The objective is the task adapter's **disagreement score**. It is ≤ 0 exactly when the pair is a flip, and it shrinks smoothly as the candidate approaches a different decision (for classification: the candidate's margin for the reference's class). Each search stops at the first flip or after `--budget` evaluations (default 200). The noise seed is fixed per (sample, target), so the objective is deterministic.

### Reproducibility

Each found flip stores:
- the transform order, the decoded parameter values and the noise seed;
- the reference and candidate decisions;
- a SHA-256 digest of the exact input tensors;
- thumbnails of the original and perturbed image.

`picasso.flips.search.replay_flip` rebuilds the input from those values. The test suite checks that the digest and decisions match exactly.
