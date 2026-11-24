"""Graph utilities for bisection: tensor types, exposure, extraction and quantization params."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

_FLOAT_TYPES = {
    onnx.TensorProto.FLOAT,
    onnx.TensorProto.FLOAT16,
    onnx.TensorProto.DOUBLE,
    onnx.TensorProto.BFLOAT16,
}


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    """Element type of every typed tensor, after shape inference."""
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001 - fall back to whatever types the model declares
        inferred = model
    types: dict[str, int] = {}
    graph = inferred.graph
    for value in [*graph.input, *graph.value_info, *graph.output]:
        if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type:
            types[value.name] = value.type.tensor_type.elem_type
    for init in graph.initializer:
        types.setdefault(init.name, init.data_type)
    return types


def producers(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    return {out: node for node in model.graph.node for out in node.output if out}


def consumers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    result: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            if name:
                result.setdefault(name, []).append(node)
    return result


def expose(model: onnx.ModelProto, names: list[str], types: dict[str, int]) -> onnx.ModelProto:
    """Copy of ``model`` with ``names`` added as graph outputs."""
    exposed = onnx.ModelProto()
    exposed.CopyFrom(model)
    present = {o.name for o in exposed.graph.output}
    for name in names:
        if name in present or name not in types:
            continue
        exposed.graph.output.append(helper.make_tensor_value_info(name, types[name], None))
        present.add(name)
    return exposed


@dataclass(frozen=True)
class Candidate:
    index: int
    node: str
    op_type: str
    tensor: str  # the node's output in the reference graph
    target_tensor: str | None  # the same node's output in the target graph
    comparable: bool
    note: str | None
    activation_inputs: tuple[str, ...]


def candidates(ref: onnx.ModelProto, target: onnx.ModelProto) -> list[Candidate]:
    """One candidate split point per reference node: its first floating-point output.

    Reference and target nodes are matched by node name, not tensor name. Quantizers and
    converters keep node names but rewire tensors: a Relu folded into the following
    QuantizeLinear disappears and the preceding Conv takes over its output name. Matching by
    name compares each node's own raw output on both sides, and a node the target removed
    is reported as not comparable instead of being blamed for its neighbour's error.
    """
    ref_types = tensor_types(ref)
    target_nodes = {n.name: n for n in target.graph.node if n.name}
    initializers = {i.name for i in ref.graph.initializer}
    result: list[Candidate] = []
    for index, node in enumerate(ref.graph.node):
        positions = [i for i, o in enumerate(node.output) if o and ref_types.get(o) in _FLOAT_TYPES]
        if not positions:
            continue
        pos = positions[0]
        acts = tuple(i for i in node.input if i and i not in initializers)
        twin = target_nodes.get(node.name) if node.name else None
        note: str | None = None
        target_tensor: str | None = None
        if twin is None:
            note = "node removed in the target graph (folded into a neighbour)"
        elif twin.op_type != node.op_type:
            note = f"target replaced {node.op_type} with {twin.op_type}"
        elif pos >= len(twin.output) or not twin.output[pos]:
            note = "target node has no matching output"
        else:
            target_tensor = twin.output[pos]
        result.append(
            Candidate(
                index=index,
                node=node.name or f"{node.op_type}_{index}",
                op_type=node.op_type,
                tensor=node.output[pos],
                target_tensor=target_tensor,
                comparable=target_tensor is not None,
                note=note,
                activation_inputs=acts,
            )
        )
    return result


def all_node_outputs(model: onnx.ModelProto) -> list[str]:
    return [o for node in model.graph.node for o in node.output if o]


def observable_tensors(optimized: Path) -> set[str] | None:
    """Tensors that still exist after the provider's graph optimizations and fusion."""
    if not optimized.exists():
        return None
    try:
        model = onnx.load(str(optimized), load_external_data=False)
    except Exception:  # noqa: BLE001 - a provider-specific format means "unknown"
        return None
    names = set(all_node_outputs(model))
    names.update(o.name for o in model.graph.output)
    return names


class SubgraphExtractor:
    """Wraps onnx.utils.Extractor so shape inference runs once per model."""

    def __init__(
        self, model: onnx.ModelProto, fallback_types: dict[str, int] | None = None
    ) -> None:
        # Extractor needs a value_info entry for every split tensor. Shape inference cannot
        # always type tensors next to quantization nodes, so missing entries are filled
        # from the reference graph's types.
        typed = onnx.shape_inference.infer_shapes(model)
        known = {v.name for v in [*typed.graph.input, *typed.graph.value_info, *typed.graph.output]}
        known.update(i.name for i in typed.graph.initializer)
        for name, elem_type in (fallback_types or {}).items():
            if name not in known:
                typed.graph.value_info.append(helper.make_tensor_value_info(name, elem_type, None))
        self._extractor = onnx.utils.Extractor(typed)

    def extract(self, inputs: list[str], outputs: list[str]) -> onnx.ModelProto:
        sub = self._extractor.extract_model(inputs, outputs)
        graph_inputs = {i.name for i in sub.graph.input}
        initializers = {i.name for i in sub.graph.initializer}
        produced = {o for n in sub.graph.node for o in n.output}
        for node in sub.graph.node:
            for name in node.input:
                if name and name not in graph_inputs | initializers | produced:
                    raise ValueError(f"subgraph needs {name!r}, which is not a split input")
        return sub


def _summarize(arr: np.ndarray) -> float | dict[str, float]:
    flat = arr.astype(np.float64).reshape(-1)
    if flat.size == 1:
        return float(flat[0])
    return {"min": float(flat.min()), "max": float(flat.max()), "count": float(flat.size)}


def quant_params(model: onnx.ModelProto, node_name: str) -> dict[str, object] | None:
    """Scales and zero points of the QuantizeLinear/DequantizeLinear pairs around a node."""
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    prod = producers(model)
    cons = consumers(model)
    node = next((n for n in model.graph.node if n.name == node_name), None)
    if node is None:
        return None
    params: dict[str, object] = {}
    for name in node.input:
        dq = prod.get(name)
        if dq is None or dq.op_type != "DequantizeLinear":
            continue
        entry: dict[str, object] = {"role": "weight" if dq.input[0] in inits else "activation"}
        if len(dq.input) > 1 and dq.input[1] in inits:
            entry["scale"] = _summarize(inits[dq.input[1]])
        if len(dq.input) > 2 and dq.input[2] in inits:
            entry["zero_point"] = _summarize(inits[dq.input[2]])
            entry["dtype"] = str(inits[dq.input[2]].dtype)
        params[f"input:{name}"] = entry
    for name in node.output:
        for q in cons.get(name, []):
            if q.op_type != "QuantizeLinear":
                continue
            entry = {"role": "output"}
            if len(q.input) > 1 and q.input[1] in inits:
                entry["scale"] = _summarize(inits[q.input[1]])
            if len(q.input) > 2 and q.input[2] in inits:
                entry["zero_point"] = _summarize(inits[q.input[2]])
            params[f"output:{name}"] = entry
    return params or None


def np_dtype(elem_type: int) -> np.dtype[np.generic]:
    return np.dtype(helper.tensor_dtype_to_np_dtype(elem_type))
