"""Reading model input and output signatures with the onnx package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import helper


@dataclass(frozen=True)
class TensorSig:
    name: str
    shape: tuple[int | str | None, ...]
    dtype: np.dtype[np.generic]

    def concrete_shape(self, batch: int = 1) -> tuple[int, ...] | None:
        dims: list[int] = []
        for i, d in enumerate(self.shape):
            if isinstance(d, int) and d > 0:
                dims.append(d)
            elif i == 0:
                dims.append(batch)
            else:
                return None
        return tuple(dims)


def _sig(value: onnx.ValueInfoProto) -> TensorSig:
    tensor_type = value.type.tensor_type
    dims: list[int | str | None] = []
    for d in tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(d.dim_param)
        else:
            dims.append(None)
    dtype = np.dtype(helper.tensor_dtype_to_np_dtype(tensor_type.elem_type))
    return TensorSig(name=value.name, shape=tuple(dims), dtype=dtype)


def model_inputs(model: onnx.ModelProto) -> list[TensorSig]:
    initializers = {init.name for init in model.graph.initializer}
    return [_sig(v) for v in model.graph.input if v.name not in initializers]


def model_outputs(model: onnx.ModelProto) -> list[TensorSig]:
    return [_sig(v) for v in model.graph.output]


def load_model(path: Path) -> onnx.ModelProto:
    return onnx.load(str(path))
