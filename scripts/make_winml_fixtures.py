"""Regenerate the tiny fixtures used by the Windows ML worker's .NET tests.

Usage: uv run python scripts/make_winml_fixtures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

OUT = Path(__file__).resolve().parents[1] / "winml" / "tests" / "Picasso.WinML.Tests" / "models"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
    scale = helper.make_tensor("two", TensorProto.FLOAT, [1], [2.0])
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["r"], name="relu"),
            helper.make_node("Mul", ["r", "two"], ["y"], name="double"),
        ],
        "relu_double",
        [x],
        [y],
        initializer=[scale],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT / "relu_double.onnx"))
    np.save(OUT / "sample_f4.npy", np.array([[-1.5, 0.0, 2.25, 4.0]], dtype=np.float32))
    np.save(OUT / "sample_i8.npy", np.arange(6, dtype=np.int64).reshape(2, 3))
    print(f"fixtures written to {OUT}")


if __name__ == "__main__":
    main()
