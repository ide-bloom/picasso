"""Building precision variants: FP16 conversion and INT8 QDQ static quantization."""

from __future__ import annotations

import contextlib
import io
import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx

from picasso._util import sha256_file
from picasso.variants.recipe import QuantRecipe, VariantRecipe

Inputs = dict[str, np.ndarray]


class VariantError(RuntimeError):
    """A variant could not be produced from the source model."""


def variant_path(out_dir: Path, recipe: VariantRecipe, source: Path) -> Path:
    # The source digest is part of the name so a cache directory shared by several
    # models never hands back a variant of the wrong one.
    return out_dir / f"{recipe.precision}-{recipe.key()}-{sha256_file(source)[:10]}.onnx"


def build_variant(
    source: Path,
    recipe: VariantRecipe,
    out_dir: Path,
    calibration: Sequence[Inputs] = (),
    *,
    seed: int = 0,
) -> Path:
    """Produce (or reuse) the variant described by ``recipe`` and return its path."""
    recipe = recipe.normalized()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = variant_path(out_dir, recipe, source)
    if target.exists():
        return target
    if recipe.precision == "fp32":
        target.write_bytes(source.read_bytes())
    elif recipe.precision == "fp16":
        convert_fp16(source, target, recipe)
    else:
        assert recipe.quant is not None
        if not calibration:
            raise VariantError("INT8 quantization needs a calibration set")
        quantize_int8(source, target, recipe.quant, calibration, seed=seed)
    return target


def convert_fp16(source: Path, target: Path, recipe: VariantRecipe) -> None:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(source))
    converted = convert_float_to_float16(
        model,
        # Keeping FP32 graph inputs and outputs means the same data feeds every variant.
        keep_io_types=True,
        op_block_list=recipe.fp16_op_block_list or None,
        node_block_list=recipe.fp16_node_block_list or None,
    )
    onnx.save(converted, str(target))


class _Reader:
    """Calibration data reader in the shape onnxruntime.quantization expects."""

    def __init__(self, samples: Sequence[Inputs]) -> None:
        self._samples = list(samples)
        self._index = 0

    def get_next(self) -> Inputs | None:
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def rewind(self) -> None:
        self._index = 0


def quantize_int8(
    source: Path,
    target: Path,
    quant: QuantRecipe,
    calibration: Sequence[Inputs],
    *,
    seed: int = 0,
) -> None:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    model = onnx.load(str(source))
    nodes_to_exclude = list(quant.nodes_to_exclude)
    if quant.op_types_to_exclude:
        excluded_types = set(quant.op_types_to_exclude)
        nodes_to_exclude += [
            n.name for n in model.graph.node if n.op_type in excluded_types and n.name
        ]
    unnamed = [n for n in model.graph.node if not n.name]
    if unnamed and nodes_to_exclude:
        raise VariantError("node exclusion needs named nodes; name every node in the model")

    method = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }[quant.calibrate_method]
    extra: dict[str, object] = {
        "ActivationSymmetric": quant.activation_symmetric,
        "WeightSymmetric": quant.weight_symmetric,
    }
    if quant.calibrate_method == "percentile":
        extra["CalibPercentile"] = quant.percentile

    samples = list(calibration)
    if len(samples) > quant.calibration_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(samples), quant.calibration_samples, replace=False))
        samples = [samples[int(i)] for i in idx]

    reader = _Reader(samples)
    inferred = onnx.shape_inference.infer_shapes(model)
    with tempfile.TemporaryDirectory(prefix="picasso-quant-") as tmp:
        staged = Path(tmp) / "model.onnx"
        onnx.save(inferred, str(staged))
        # The quantizer logs advice through the root logger on every call; keep runs readable.
        root = logging.getLogger()
        previous = root.level
        root.setLevel(logging.ERROR)
        try:
            # Some calibrators print progress with print(); keep stdout for Picasso's output.
            with contextlib.redirect_stdout(io.StringIO()):
                quantize_static(
                    str(staged),
                    str(target),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    per_channel=quant.per_channel,
                    activation_type=QuantType.QUInt8
                    if not quant.activation_symmetric
                    else QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    nodes_to_exclude=nodes_to_exclude or None,
                    calibrate_method=method,
                    extra_options=extra,
                )
        except Exception as exc:
            target.unlink(missing_ok=True)
            raise VariantError(f"INT8 quantization failed: {exc}") from exc
        finally:
            root.setLevel(previous)
    if nodes_to_exclude:
        quantized = onnx.load(str(target))
        strip_input_qdq(quantized, set(nodes_to_exclude))
        onnx.save(quantized, str(target))


def strip_input_qdq(model: onnx.ModelProto, node_names: set[str]) -> int:
    """Feed excluded nodes the original FP32 activations instead of a Q->DQ round trip.

    ``nodes_to_exclude`` only stops the quantizer from quantizing a node itself. If the
    producer of its input is quantized, the input still passes through QuantizeLinear and
    DequantizeLinear, so the node computes on 8-bit values anyway. Rewiring the input to the
    tensor before the QuantizeLinear makes the exclusion mean "keep this node in FP32".
    Weight DequantizeLinear nodes (fed by initializers) are left alone on purpose: only
    activations are restored, matching how ORT treats excluded nodes' weights.
    Returns the number of rewired inputs.
    """
    producers = {out: n for n in model.graph.node for out in n.output}
    rewired = 0
    for node in model.graph.node:
        if node.name not in node_names:
            continue
        for i, name in enumerate(node.input):
            dq = producers.get(name)
            if dq is None or dq.op_type != "DequantizeLinear":
                continue
            q = producers.get(dq.input[0])
            if q is None or q.op_type != "QuantizeLinear":
                continue
            node.input[i] = q.input[0]
            rewired += 1
    _prune_dead_nodes(model)
    return rewired


def _prune_dead_nodes(model: onnx.ModelProto) -> None:
    graph = model.graph
    if any(
        a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for n in graph.node
        for a in n.attribute
    ):
        # Control-flow subgraphs can reference outer tensors implicitly; keep everything.
        return
    needed = {o.name for o in graph.output}
    keep: list[onnx.NodeProto] = []
    for node in reversed(list(graph.node)):
        if any(o in needed for o in node.output):
            keep.append(node)
            needed.update(i for i in node.input if i)
    if len(keep) == len(graph.node):
        return
    keep.reverse()
    del graph.node[:]
    graph.node.extend(keep)
    used = {i for n in graph.node for i in n.input}
    live_inits = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(live_inits)
