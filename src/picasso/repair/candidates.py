"""Candidate fixes generated from bisection evidence."""

from __future__ import annotations

import onnx
from pydantic import BaseModel, Field

from picasso.bisect.localize import BisectResult
from picasso.engines.protocol import OPT_LEVELS
from picasso.engines.registry import get_engine
from picasso.run import ConfigSpec
from picasso.variants.recipe import QuantRecipe, VariantRecipe

# Operators whose outputs are known to be sensitive to reduced precision: exponentials and
# normalizations amplify small input errors or need a wide dynamic range.
SENSITIVE_OPS = (
    "Softmax",
    "LogSoftmax",
    "LayerNormalization",
    "Exp",
    "Log",
    "Pow",
    "Sqrt",
    "Reciprocal",
    "Div",
    "ReduceMean",
    "InstanceNormalization",
)


class Candidate(BaseModel):
    id: str
    kind: str
    description: str
    evidence: str
    config: ConfigSpec
    changes: dict[str, object] = Field(default_factory=dict)


def _with(base: ConfigSpec, cid: str, **updates: object) -> ConfigSpec:
    return base.model_copy(update={"id": f"{base.id}+{cid}", **updates}, deep=True)


def generate_candidates(
    target: ConfigSpec,
    model: onnx.ModelProto,
    evidence: BisectResult | None,
    *,
    max_candidates: int = 8,
    top_nodes: int = 3,
) -> list[Candidate]:
    """Ordered from the most to the least evidence-backed fix."""
    out: list[Candidate] = []
    recipe = target.recipe.normalized()
    present_ops = {n.op_type for n in model.graph.node}
    threshold = evidence.threshold if evidence else 0.0
    hot = [
        n
        for n in (evidence.nodes if evidence else [])
        if n.local is not None and n.local > threshold
    ]
    hot.sort(key=lambda n: -(n.local or 0.0))
    hot = hot[:top_nodes]

    if recipe.precision == "int8":
        quant = recipe.quant or QuantRecipe()
        for n in hot:
            new = quant.model_copy(
                update={"nodes_to_exclude": sorted({*quant.nodes_to_exclude, n.node})}
            )
            out.append(
                Candidate(
                    id=f"exclude-{n.node}",
                    kind="exclude_nodes",
                    description=f"Keep {n.node} ({n.op_type}) and its inputs in FP32",
                    evidence=f"local error {n.local:.3g} on "
                    f"{evidence.sample_id if evidence else ''}",
                    config=_with(
                        target, f"exclude-{n.node}", recipe=recipe.model_copy(update={"quant": new})
                    ),
                    changes={"nodes_to_exclude": new.nodes_to_exclude},
                )
            )
        if len(hot) > 1:
            names = sorted({*quant.nodes_to_exclude, *(n.node for n in hot)})
            new = quant.model_copy(update={"nodes_to_exclude": names})
            out.append(
                Candidate(
                    id=f"exclude-top{len(hot)}",
                    kind="exclude_nodes",
                    description=f"Keep the top {len(hot)} contributors in FP32",
                    evidence=", ".join(f"{n.node}={n.local:.3g}" for n in hot),
                    config=_with(
                        target,
                        f"exclude-top{len(hot)}",
                        recipe=recipe.model_copy(update={"quant": new}),
                    ),
                    changes={"nodes_to_exclude": names},
                )
            )
        sensitive = sorted(present_ops & set(SENSITIVE_OPS))
        if sensitive:
            new = quant.model_copy(update={"op_types_to_exclude": sensitive})
            out.append(
                Candidate(
                    id="keep-sensitive-ops",
                    kind="exclude_op_types",
                    description=f"Keep sensitive operators in FP32: {', '.join(sensitive)}",
                    evidence="operator types known to be precision-sensitive",
                    config=_with(
                        target,
                        "keep-sensitive-ops",
                        recipe=recipe.model_copy(update={"quant": new}),
                    ),
                    changes={"op_types_to_exclude": sensitive},
                )
            )
        for method in ("entropy", "percentile", "minmax"):
            if method == quant.calibrate_method:
                continue
            new = quant.model_copy(update={"calibrate_method": method})
            out.append(
                Candidate(
                    id=f"calib-{method}",
                    kind="calibration",
                    description=f"Calibrate activations with {method} "
                    f"instead of {quant.calibrate_method}",
                    evidence="range estimation decides how outliers are clipped",
                    config=_with(
                        target, f"calib-{method}", recipe=recipe.model_copy(update={"quant": new})
                    ),
                    changes={"calibrate_method": method},
                )
            )
        new = quant.model_copy(update={"per_channel": not quant.per_channel})
        out.append(
            Candidate(
                id=f"per-channel-{'on' if new.per_channel else 'off'}",
                kind="calibration",
                description=f"{'Enable' if new.per_channel else 'Disable'} "
                "per-channel weight quantization",
                evidence="per-channel scales follow weight ranges channel by channel",
                config=_with(
                    target,
                    f"per-channel-{'on' if new.per_channel else 'off'}",
                    recipe=recipe.model_copy(update={"quant": new}),
                ),
                changes={"per_channel": new.per_channel},
            )
        )
        new = quant.model_copy(update={"activation_symmetric": not quant.activation_symmetric})
        label = "symmetric" if new.activation_symmetric else "asymmetric"
        out.append(
            Candidate(
                id=f"activations-{label}",
                kind="symmetry",
                description=f"Use {label} activation quantization",
                evidence="the zero point decides how the activation range maps to 8 bits",
                config=_with(
                    target, f"activations-{label}", recipe=recipe.model_copy(update={"quant": new})
                ),
                changes={"activation_symmetric": new.activation_symmetric},
            )
        )
    elif recipe.precision == "fp16":
        if hot:
            nodes = sorted({*recipe.fp16_node_block_list, *(n.node for n in hot)})
            out.append(
                Candidate(
                    id="fp16-keep-top-nodes",
                    kind="exclude_nodes",
                    description=f"Keep {', '.join(n.node for n in hot)} in FP32",
                    evidence=", ".join(f"{n.node}={n.local:.3g}" for n in hot),
                    config=_with(
                        target,
                        "fp16-keep-top-nodes",
                        recipe=VariantRecipe(
                            precision="fp16",
                            fp16_node_block_list=nodes,
                            fp16_op_block_list=recipe.fp16_op_block_list,
                        ),
                    ),
                    changes={"fp16_node_block_list": nodes},
                )
            )
        sensitive = sorted(present_ops & set(SENSITIVE_OPS))
        if sensitive:
            out.append(
                Candidate(
                    id="fp16-keep-sensitive-ops",
                    kind="exclude_op_types",
                    description=f"Keep sensitive operators in FP32: {', '.join(sensitive)}",
                    evidence="operator types known to be precision-sensitive",
                    config=_with(
                        target,
                        "fp16-keep-sensitive-ops",
                        recipe=recipe.model_copy(update={"fp16_op_block_list": sensitive}),
                    ),
                    changes={"fp16_op_block_list": sensitive},
                )
            )

    for level in OPT_LEVELS:
        # "extended" only adds fusions for specific providers; disable and basic are the
        # informative alternatives to the default.
        if level in {target.opt_level, "extended"}:
            continue
        out.append(
            Candidate(
                id=f"opt-{level}",
                kind="optimization_level",
                description=f"Graph optimization level {level} instead of {target.opt_level}",
                evidence="fusions can change accumulation order and kernels",
                config=_with(target, f"opt-{level}", opt_level=level),
                changes={"graph_optimization_level": level},
            )
        )
    for option in get_engine(target.engine).tunables:
        if target.provider_options.get(option.key) == option.value:
            continue
        out.append(
            Candidate(
                id=f"option-{option.key}",
                kind="provider_option",
                description=f"Set provider option {option.key}={option.value}",
                evidence=option.reason,
                config=_with(
                    target,
                    f"option-{option.key}",
                    provider_options={**target.provider_options, option.key: option.value},
                ),
                changes={"provider_options": {option.key: option.value}},
            )
        )
    return out[:max_candidates]
