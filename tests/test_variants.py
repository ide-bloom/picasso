from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

import synthetic
from picasso.variants.build import VariantError, build_variant, strip_input_qdq
from picasso.variants.recipe import QuantRecipe, VariantRecipe


def run_model(path: Path, feeds: list[dict[str, np.ndarray]]) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.stack([session.run(None, f)[0] for f in feeds])


def image_feeds(count: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
    return [
        {"image": (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]}
        for img in synthetic.smooth_images(count, seed=seed)
    ]


@pytest.mark.parametrize(
    ("name", "model", "feeds"),
    [
        ("cnn", synthetic.cnn(), image_feeds(16)),
        (
            "mlp",
            synthetic.mlp(),
            [
                {"x": np.random.default_rng(i).standard_normal((1, 6)).astype(np.float32)}
                for i in range(16)
            ],
        ),
        (
            "attention",
            synthetic.attention(),
            [
                {"x": np.random.default_rng(i).standard_normal((1, 8, 16)).astype(np.float32)}
                for i in range(16)
            ],
        ),
        (
            "detection",
            synthetic.detection_head(),
            [
                {"x": np.random.default_rng(i).standard_normal((1, 8)).astype(np.float32)}
                for i in range(16)
            ],
        ),
    ],
)
def test_fp16_stays_within_tolerance(
    tmp_path: Path, name: str, model: onnx.ModelProto, feeds: list[dict[str, np.ndarray]]
) -> None:
    src = synthetic.save(model, tmp_path / f"{name}.onnx")
    fp16 = build_variant(src, VariantRecipe(precision="fp16"), tmp_path / "v")
    ref, out = run_model(src, feeds), run_model(fp16, feeds)
    assert out.dtype == np.float32  # graph I/O stays FP32
    # Arm64 CPUs run FP16 kernels natively (x64 widens to FP32), so allow FP16-level error
    # on logits of magnitude ~1-3.
    np.testing.assert_allclose(out, ref, rtol=5e-2, atol=1e-1)


def test_int8_quantization_runs(tmp_path: Path) -> None:
    src = synthetic.save(synthetic.cnn(), tmp_path / "cnn.onnx")
    feeds = image_feeds(32)
    int8 = build_variant(src, VariantRecipe(precision="int8"), tmp_path / "v", feeds)
    ops = {n.op_type for n in onnx.load(str(int8)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    ref, out = run_model(src, feeds), run_model(int8, feeds)
    agree = (ref.argmax(-1) == out.argmax(-1)).mean()
    assert agree > 0.8


@pytest.mark.parametrize("method", ["minmax", "entropy", "percentile"])
def test_calibration_methods_and_options(tmp_path: Path, method: str) -> None:
    src = synthetic.save(synthetic.mlp(), tmp_path / "mlp.onnx")
    feeds = [
        {"x": np.random.default_rng(i).standard_normal((1, 6)).astype(np.float32)}
        for i in range(32)
    ]
    recipe = VariantRecipe(
        precision="int8",
        quant=QuantRecipe(calibrate_method=method, per_channel=True, activation_symmetric=True),  # type: ignore[arg-type]
    )
    path = build_variant(src, recipe, tmp_path / "v", feeds)
    assert run_model(path, feeds).shape == (32, 1, 3)


def test_badly_quantized_layer_produces_flips(tmp_path: Path) -> None:
    feeds = image_feeds(120)
    healthy = synthetic.save(synthetic.cnn(), tmp_path / "healthy.onnx")
    planted = synthetic.save(synthetic.cnn(planted=True), tmp_path / "planted.onnx")

    def flip_rate(path: Path) -> float:
        int8 = build_variant(path, VariantRecipe(precision="int8"), tmp_path / "v", feeds[:64])
        return float(
            (run_model(path, feeds).argmax(-1) != run_model(int8, feeds).argmax(-1)).mean()
        )

    planted_rate, healthy_rate = flip_rate(planted), flip_rate(healthy)
    assert planted_rate > 0.2
    assert planted_rate > 2 * healthy_rate


def test_excluding_a_node_keeps_its_inputs_in_fp32(tmp_path: Path) -> None:
    src = synthetic.save(synthetic.cnn(planted=True), tmp_path / "planted.onnx")
    recipe = VariantRecipe(precision="int8", quant=QuantRecipe(nodes_to_exclude=["planted_conv"]))
    path = build_variant(src, recipe, tmp_path / "v", image_feeds(32))
    graph = onnx.load(str(path)).graph
    producers = {o: n for n in graph.node for o in n.output}
    planted_node = next(n for n in graph.node if n.name == "planted_conv")
    assert producers[planted_node.input[0]].op_type == "Conv"  # fed by conv2 directly
    # Running the strip again is a no-op.
    model = onnx.load(str(path))
    assert strip_input_qdq(model, {"planted_conv"}) == 0


def test_variant_cache_is_keyed_by_recipe_and_source(tmp_path: Path) -> None:
    a = synthetic.save(synthetic.mlp(seed=1), tmp_path / "a.onnx")
    b = synthetic.save(synthetic.mlp(seed=2), tmp_path / "b.onnx")
    pa = build_variant(a, VariantRecipe(precision="fp16"), tmp_path / "v")
    pb = build_variant(b, VariantRecipe(precision="fp16"), tmp_path / "v")
    assert pa != pb
    assert build_variant(a, VariantRecipe(precision="fp16"), tmp_path / "v") == pa
    assert (
        VariantRecipe(precision="int8").key()
        == VariantRecipe(precision="int8", quant=QuantRecipe()).key()
    )
    assert VariantRecipe(precision="fp32", quant=QuantRecipe()).normalized().quant is None


def test_int8_needs_calibration(tmp_path: Path) -> None:
    src = synthetic.save(synthetic.mlp(), tmp_path / "mlp.onnx")
    with pytest.raises(VariantError, match="calibration"):
        build_variant(src, VariantRecipe(precision="int8"), tmp_path / "v")
