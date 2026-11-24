"""Synthetic ONNX models with fixed (seeded) weights, built with onnx.helper.

These are the only models the repository contains; they keep every test offline and fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

OPSET = 17


def _init(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(np.ascontiguousarray(value), name)


def _model(
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    inits: list[onnx.TensorProto],
    name: str,
) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def cnn(
    *,
    seed: int = 0,
    classes: int = 10,
    size: int = 16,
    planted: bool = False,
    logit_scale: float = 1.0,
) -> onnx.ModelProto:
    """A small image classifier: conv-relu-conv-[planted 1x1 conv]-relu-pool-fc.

    With ``planted=True`` the second conv emits one outlier channel (~500) that the planted
    1x1 conv ignores in FP32 (its weights for that channel are zero). Per-tensor INT8
    quantization of the planted conv's input must cover the outlier, which crushes the
    other channels to a handful of levels and flips decisions. Excluding the planted node
    from quantization repairs it.
    """
    rng = np.random.default_rng(seed)
    f32 = np.float32
    w1 = (rng.standard_normal((8, 3, 3, 3)) * 0.4).astype(f32)
    b1 = (rng.standard_normal(8) * 0.1).astype(f32)
    w2 = (rng.standard_normal((8, 8, 3, 3)) * 0.25).astype(f32)
    b2 = (rng.standard_normal(8) * 0.1).astype(f32)
    wp = (rng.standard_normal((8, 8, 1, 1)) * 0.5).astype(f32)
    bp = (rng.standard_normal(8) * 0.1).astype(f32)
    pooled = 8 * (size // 4) ** 2
    wf = (rng.standard_normal((classes, pooled)) * logit_scale / np.sqrt(pooled)).astype(f32)
    bf = (rng.standard_normal(classes) * 0.1 * logit_scale).astype(f32)
    if planted:
        w2[7] = 0.0
        b2[7] = 500.0
        wp[:, 7] = 0.0
    feature_nodes = [
        helper.make_node("Conv", ["image", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["feat"], name="conv2", pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["feat", "wp", "bp"], ["mix"], name="planted_conv"),
        helper.make_node("Relu", ["mix"], ["r2"], name="relu2"),
        helper.make_node(
            "AveragePool", ["r2"], ["gap"], name="pool", kernel_shape=[4, 4], strides=[4, 4]
        ),
        helper.make_node("Flatten", ["gap"], ["flat"], name="flatten"),
    ]
    inits = [
        _init("w1", w1),
        _init("b1", b1),
        _init("w2", w2),
        _init("b2", b2),
        _init("wp", wp),
        _init("bp", bp),
    ]
    image_info = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, size, size])
    # Standardize the pooled features on synthetic images so the classifier spreads its
    # decisions over the classes instead of always picking the same one.
    features = _model(
        feature_nodes,
        [image_info],
        [helper.make_tensor_value_info("flat", TensorProto.FLOAT, [1, pooled])],
        inits,
        "features",
    )
    feats = _run_features(features, smooth_images(64, size=size, seed=seed + 1000))
    mean = feats.mean(axis=0)
    std = np.full_like(mean, feats.std(axis=0).mean() + 1e-6)
    wf = (wf / std[None, :]).astype(f32)
    bf = (bf - wf @ mean).astype(f32)
    nodes = [
        *feature_nodes,
        helper.make_node("Gemm", ["flat", "wf", "bf"], ["logits"], name="fc", transB=1),
    ]
    inits += [_init("wf", wf), _init("bf", bf)]
    return _model(
        nodes,
        [image_info],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, classes])],
        inits,
        "planted_cnn" if planted else "cnn",
    )


def mlp(*, seed: int = 0, features: int = 6, hidden: int = 16, classes: int = 3) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    f32 = np.float32
    w1 = (rng.standard_normal((features, hidden)) * 0.6).astype(f32)
    b1 = (rng.standard_normal(hidden) * 0.1).astype(f32)
    w2 = (rng.standard_normal((hidden, classes)) * 0.6).astype(f32)
    b2 = (rng.standard_normal(classes) * 0.1).astype(f32)
    nodes = [
        helper.make_node("MatMul", ["x", "w1"], ["h"], name="fc1"),
        helper.make_node("Add", ["h", "b1"], ["hb"], name="fc1_bias"),
        helper.make_node("Relu", ["hb"], ["hr"], name="relu"),
        helper.make_node("MatMul", ["hr", "w2"], ["o"], name="fc2"),
        helper.make_node("Add", ["o", "b2"], ["logits"], name="fc2_bias"),
    ]
    return _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, features])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, classes])],
        [_init("w1", w1), _init("b1", b1), _init("w2", w2), _init("b2", b2)],
        "mlp",
    )


def regressor(*, seed: int = 0, features: int = 6) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((features, 1)) * 0.5).astype(np.float32)
    nodes = [helper.make_node("MatMul", ["x", "w"], ["y"], name="linear")]
    return _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, features])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        [_init("w", w)],
        "regressor",
    )


def binary_classifier(*, seed: int = 0, features: int = 6) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((features, 1)) * 0.8).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["z"], name="linear"),
        helper.make_node("Sigmoid", ["z"], ["p"], name="sigmoid"),
    ]
    return _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, features])],
        [helper.make_tensor_value_info("p", TensorProto.FLOAT, [1, 1])],
        [_init("w", w)],
        "binary",
    )


def attention(*, seed: int = 0, tokens: int = 8, dim: int = 16) -> onnx.ModelProto:
    """Single-head self-attention with layer norm, producing a pooled embedding."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    wq, wk, wv, wo = ((rng.standard_normal((dim, dim)) * 0.3).astype(f32) for _ in range(4))
    scale = np.array(1.0 / np.sqrt(dim), dtype=f32)
    gamma = np.ones(dim, f32)
    beta = np.zeros(dim, f32)
    nodes = [
        helper.make_node("MatMul", ["x", "wq"], ["q"], name="q_proj"),
        helper.make_node("MatMul", ["x", "wk"], ["k"], name="k_proj"),
        helper.make_node("MatMul", ["x", "wv"], ["v"], name="v_proj"),
        helper.make_node("Transpose", ["k"], ["kt"], name="k_t", perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "kt"], ["scores"], name="qk"),
        helper.make_node("Mul", ["scores", "scale"], ["scaled"], name="scale"),
        helper.make_node("Softmax", ["scaled"], ["attn"], name="softmax", axis=-1),
        helper.make_node("MatMul", ["attn", "v"], ["ctx"], name="attn_v"),
        helper.make_node("MatMul", ["ctx", "wo"], ["proj"], name="o_proj"),
        helper.make_node("Add", ["proj", "x"], ["resid"], name="residual"),
        helper.make_node(
            "LayerNormalization", ["resid", "gamma", "beta"], ["normed"], name="ln", axis=-1
        ),
        helper.make_node("ReduceMean", ["normed"], ["pooled"], name="pool", axes=[1], keepdims=0),
    ]
    return _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, tokens, dim])],
        [helper.make_tensor_value_info("pooled", TensorProto.FLOAT, [1, dim])],
        [
            _init("wq", wq),
            _init("wk", wk),
            _init("wv", wv),
            _init("wo", wo),
            _init("scale", scale),
            _init("gamma", gamma),
            _init("beta", beta),
        ],
        "attention",
    )


def detection_head(*, seed: int = 0, features: int = 8, anchors: int = 6) -> onnx.ModelProto:
    """Maps a feature vector to [anchors, 6] rows: x1, y1, x2, y2, score, class."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    centers = rng.uniform(0.2, 0.8, size=(anchors, 2)).astype(f32)
    sizes = rng.uniform(0.1, 0.3, size=(anchors, 2)).astype(f32)
    base = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)  # [A, 4]
    w_off = (rng.standard_normal((features, anchors * 4)) * 0.01).astype(f32)
    w_score = (rng.standard_normal((features, anchors)) * 1.0).astype(f32)
    classes = (np.arange(anchors) % 3).astype(f32).reshape(1, anchors, 1)
    nodes = [
        helper.make_node("MatMul", ["x", "w_off"], ["off"], name="box_head"),
        helper.make_node("Reshape", ["off", "shape_a4"], ["off4"], name="box_reshape"),
        helper.make_node("Add", ["off4", "base"], ["boxes"], name="box_decode"),
        helper.make_node("MatMul", ["x", "w_score"], ["logit"], name="score_head"),
        helper.make_node("Sigmoid", ["logit"], ["score"], name="score_sigmoid"),
        helper.make_node("Reshape", ["score", "shape_a1"], ["score3"], name="score_reshape"),
        helper.make_node("Concat", ["boxes", "score3", "classes"], ["det"], name="concat", axis=2),
    ]
    return _model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, features])],
        [helper.make_tensor_value_info("det", TensorProto.FLOAT, [1, anchors, 6])],
        [
            _init("w_off", w_off),
            _init("w_score", w_score),
            _init("base", base.reshape(1, anchors, 4)),
            _init("classes", classes),
            _init("shape_a4", np.array([1, anchors, 4], np.int64)),
            _init("shape_a1", np.array([1, anchors, 1], np.int64)),
        ],
        "detection_head",
    )


def save(model: onnx.ModelProto, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _run_features(model: onnx.ModelProto, images: list[np.ndarray]) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rows = []
    for img in images:
        x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        rows.append(session.run(None, {"image": x})[0][0])
    return np.stack(rows)


def smooth_images(count: int, *, size: int = 16, seed: int = 0) -> list[np.ndarray]:
    """Random low-frequency patterns plus noise, as HxWx3 uint8 arrays."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    images = []
    for _ in range(count):
        channels = []
        for _ in range(3):
            fx, fy, phase = rng.uniform(0.5, 3.0), rng.uniform(0.5, 3.0), rng.uniform(0, 6.3)
            wave = np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)
            channels.append(0.5 + 0.35 * wave + rng.normal(0, 0.05, (size, size)))
        images.append(np.clip(np.stack(channels, axis=-1) * 255, 0, 255).astype(np.uint8))
    return images


def write_images(
    folder: Path, count: int, *, size: int = 16, seed: int = 0, labels: int = 0
) -> Path:
    """Smooth random images saved as PNG files, optionally in class sub-folders."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, arr in enumerate(smooth_images(count, size=size, seed=seed)):
        sub = folder / f"class{i % labels}" if labels else folder
        sub.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, "RGB").save(sub / f"img{i:04d}.png")
    return folder


def write_numpy(folder: Path, count: int, shape: tuple[int, ...], *, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        np.save(folder / f"x{i:04d}.npy", rng.standard_normal(shape).astype(np.float32))
    return folder
