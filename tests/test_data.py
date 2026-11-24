from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import soundfile
from PIL import Image

import synthetic
from picasso.data.config import DataConfig
from picasso.data.loaders import AudioClip, DataError, Item, detect_kind, open_source
from picasso.data.sampling import sample_items, split_for
from picasso.data.transforms import Params, TransformChain, available_transforms
from picasso.model import TensorSig, model_inputs


def sig(name: str, shape: tuple[int | str | None, ...]) -> TensorSig:
    return TensorSig(name=name, shape=shape, dtype=np.dtype(np.float32))


def test_image_source_shapes_labels_and_normalization(tmp_path: Path) -> None:
    synthetic.write_images(tmp_path / "imgs", 6, size=20, labels=2)
    cfg = DataConfig(path=tmp_path / "imgs", mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
    src = open_source(cfg, [sig("image", (1, 3, 16, 16))])
    items = src.items()
    assert len(items) == 6
    assert {it.label for it in items} == {"class0", "class1"}
    x = src.load(items[0])["image"]
    assert x.shape == (1, 3, 16, 16) and x.dtype == np.float32
    assert float(x.min()) >= -2.1 and float(x.max()) <= 2.1


def test_image_source_nhwc_and_bgr(tmp_path: Path) -> None:
    folder = tmp_path / "imgs"
    folder.mkdir()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(folder / "red.png")
    src = open_source(DataConfig(path=folder, channel_order="bgr"), [sig("x", (1, 8, 8, 3))])
    x = src.load(src.items()[0])["x"]
    assert x.shape == (1, 8, 8, 3)
    assert x[0, 0, 0].tolist() == [0.0, 0.0, 1.0]


def test_audio_source_resamples_and_pads(tmp_path: Path) -> None:
    folder = tmp_path / "wav"
    folder.mkdir()
    t = np.arange(8000) / 8000
    soundfile.write(
        folder / "tone.wav", (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 8000
    )
    src = open_source(DataConfig(path=folder, sample_rate=16000), [sig("audio", (1, 20000))])
    raw = src.load_raw(src.items()[0])
    assert isinstance(raw, AudioClip) and raw.sample_rate == 8000
    x = src.load(src.items()[0])["audio"]
    assert x.shape == (1, 20000)
    assert np.all(x[0, 16100:] == 0)


def test_numpy_source_adds_batch_and_reads_npz(tmp_path: Path) -> None:
    folder = tmp_path / "np"
    synthetic.write_numpy(folder, 3, (4,))
    np.savez(folder / "multi.npz", a=np.ones((1, 4), np.float32), b=np.zeros((1, 2), np.float32))
    single = open_source(
        DataConfig(path=folder, kind="numpy", input_name="a"), [sig("a", (1, 4)), sig("b", (1, 2))]
    )
    items = {it.id: it for it in single.items()}
    assert single.load(items["x0000.npy"])["a"].shape == (1, 4)
    both = single.load(items["multi.npz"])
    assert set(both) == {"a", "b"}


def test_tabular_source_csv_and_parquet(tmp_path: Path) -> None:
    folder = tmp_path / "tab"
    folder.mkdir()
    df = pl.DataFrame({"f1": [0.0, 1.0, 2.0], "f2": [10.0, 20.0, 30.0], "y": ["a", "b", "a"]})
    df.write_csv(folder / "part1.csv")
    df.write_parquet(folder / "part2.parquet")
    src = open_source(DataConfig(path=folder, label_column="y"), [sig("x", (1, 2))])
    items = src.items()
    assert len(items) == 6
    assert items[0].label == "a"
    assert src.load(items[1])["x"].tolist() == [[1.0, 20.0]]
    ranges = src.feature_ranges()
    assert ranges is not None
    low, high = ranges
    assert low.tolist() == [0.0, 10.0] and high.tolist() == [2.0, 30.0]


def test_hook_source(tmp_path: Path) -> None:
    hook = tmp_path / "hook.py"
    hook.write_text(
        "import numpy as np\n"
        "def load(path):\n"
        "    return np.full((1, 3), float(path.read_text()), dtype=np.float32)\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        (data / f"{i}.txt").write_text(str(i), encoding="utf-8")
    src = open_source(DataConfig(path=data, hook=f"{hook}:load"), [sig("x", (1, 3))])
    assert detect_kind(src.config) == "hook"
    assert src.load(src.items()[2])["x"].tolist() == [[2.0, 2.0, 2.0]]


def test_hook_errors(tmp_path: Path) -> None:
    hook = tmp_path / "hook.py"
    hook.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(DataError, match="no function"):
        open_source(DataConfig(path=tmp_path, hook=f"{hook}:load"), [sig("x", (1,))])


def test_detect_kind_and_errors(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no supported"):
        detect_kind(DataConfig(path=tmp_path))
    synthetic.write_numpy(tmp_path, 2, (3,))
    assert detect_kind(DataConfig(path=tmp_path)) == "numpy"
    with pytest.raises(DataError, match="several inputs"):
        open_source(DataConfig(path=tmp_path), [sig("a", (1, 3)), sig("b", (1, 3))]).primary  # noqa: B018


def test_sampling_is_deterministic_and_order_independent() -> None:
    items = [Item(id=f"f{i:03d}", label=None, source="") for i in range(100)]
    a = sample_items(items, 10, seed=1)
    b = sample_items(list(reversed(items)), 10, seed=1)
    assert [i.id for i in a] == [i.id for i in b]
    assert [i.id for i in sample_items(items, 10, seed=2)] != [i.id for i in a]
    assert len(sample_items(items, 500, seed=1)) == 100


def test_split_is_stable_per_item() -> None:
    splits = [split_for(f"id{i}", 0, 0.3) for i in range(2000)]
    share = splits.count("holdout") / len(splits)
    assert 0.25 < share < 0.35
    assert split_for("id7", 0, 0.3) == splits[7]
    assert split_for("anything", 0, 0.0) == "dev"


def test_transforms_identity_is_a_no_op(tmp_path: Path) -> None:
    synthetic.write_images(tmp_path, 1, size=16)
    src = open_source(DataConfig(path=tmp_path), [sig("image", (1, 3, 16, 16))])
    chain = TransformChain(src)
    assert {t.name for t in chain.transforms} == set(available_transforms(src.kind))
    raw = src.load_raw(src.items()[0])
    same = chain.apply(raw, chain.decode(chain.identity()), noise_seed=1)
    np.testing.assert_array_equal(np.asarray(raw), np.asarray(same))


def test_transforms_replay_exactly(tmp_path: Path) -> None:
    synthetic.write_images(tmp_path, 1, size=16)
    src = open_source(DataConfig(path=tmp_path), [sig("image", (1, 3, 16, 16))])
    chain = TransformChain(src)
    params = chain.decode(np.random.default_rng(0).uniform(size=chain.dim))
    raw = src.load_raw(src.items()[0])
    a = src.preprocess(chain.apply(raw, params, 42))["image"]
    b = src.preprocess(TransformChain(src, list(params)).apply(raw, params, 42))["image"]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, src.preprocess(raw)["image"])


def test_audio_and_tabular_transforms(tmp_path: Path) -> None:
    clip = AudioClip(np.sin(np.linspace(0, 50, 16000)).astype(np.float32), 16000)
    folder = tmp_path / "wav"
    folder.mkdir()
    soundfile.write(folder / "a.wav", clip.samples, 16000)
    src = open_source(DataConfig(path=folder), [sig("audio", (1, 16000))])
    chain = TransformChain(src, ["gain", "resample", "noise"])
    params: Params = {"gain": {"db": -6.0}, "resample": {"factor": 1.05}, "noise": {"level": 0.01}}
    out = chain.apply(clip, params, 3)
    assert isinstance(out, AudioClip)
    assert float(np.abs(out.samples).max()) < float(np.abs(clip.samples).max())

    tab = tmp_path / "tab.csv"
    pl.DataFrame({"a": [0.0, 10.0], "b": [5.0, 6.0]}).write_csv(tab)
    tsrc = open_source(DataConfig(path=tab), [sig("x", (1, 2))])
    tchain = TransformChain(tsrc)
    assert tchain.dim == 2
    jittered = tchain.apply(np.array([10.0, 5.0]), {"jitter": {"f0": 1.0, "f1": -1.0}}, 0)
    assert isinstance(jittered, np.ndarray)
    assert jittered.tolist() == [10.0, 5.0]  # clipped to the observed range


def test_unknown_transform_is_rejected(tmp_path: Path) -> None:
    synthetic.write_numpy(tmp_path, 1, (3,))
    src = open_source(DataConfig(path=tmp_path), [sig("x", (1, 3))])
    with pytest.raises(ValueError, match="do not apply"):
        TransformChain(src, ["jpeg"])


def test_model_inputs_skip_initializers(tmp_path: Path) -> None:
    model = synthetic.mlp()
    inputs = model_inputs(model)
    assert [i.name for i in inputs] == ["x"]
    assert inputs[0].concrete_shape() == (1, 6)
