"""Data sources: images, WAV audio, NumPy arrays, CSV/Parquet tables and Python hooks.

Each source separates loading the *raw* item (an image, an audio clip, a feature row) from
preprocessing it into model inputs. Flip search perturbs the raw item with realistic
transforms and re-runs the same preprocessing, so found flips stay explainable.
"""

from __future__ import annotations

import importlib.util
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import soundfile
from PIL import Image
from scipy import signal

from picasso.data.config import DataConfig
from picasso.model import TensorSig

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
AUDIO_EXTS = {".wav", ".flac"}
NUMPY_EXTS = {".npy", ".npz"}
TABULAR_EXTS = {".csv", ".parquet"}

_RESAMPLE = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


class RawKind(StrEnum):
    IMAGE = "image"
    AUDIO = "audio"
    TABULAR = "tabular"
    TENSOR = "tensor"


@dataclass(frozen=True)
class AudioClip:
    samples: np.ndarray
    sample_rate: int


Raw = Image.Image | AudioClip | np.ndarray | dict[str, np.ndarray]
Inputs = dict[str, np.ndarray]


@dataclass(frozen=True)
class Item:
    id: str
    label: str | None
    source: str


class DataError(ValueError):
    """The data folder or its configuration is not usable with this model."""


def _files(root: Path, exts: set[str]) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in exts else []
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")
    )


def _label_for(root: Path, path: Path) -> str | None:
    if root.is_file():
        return None
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else None


def _rel_id(root: Path, path: Path) -> str:
    return path.name if root.is_file() else path.relative_to(root).as_posix()


class DataSource(ABC):
    kind: RawKind

    def __init__(self, config: DataConfig, inputs: list[TensorSig]) -> None:
        if not inputs:
            raise DataError("the model has no inputs")
        self.config = config
        self.inputs = inputs
        self.root = config.path
        if not self.root.exists():
            raise DataError(f"data path does not exist: {self.root}")

    @property
    def primary(self) -> TensorSig:
        if self.config.input_name:
            for sig in self.inputs:
                if sig.name == self.config.input_name:
                    return sig
            raise DataError(f"model has no input named {self.config.input_name!r}")
        if len(self.inputs) > 1:
            raise DataError("the model has several inputs; use --input-name, .npz files or a hook")
        return self.inputs[0]

    @abstractmethod
    def items(self) -> list[Item]: ...

    @abstractmethod
    def load_raw(self, item: Item) -> Raw: ...

    @abstractmethod
    def preprocess(self, raw: Raw) -> Inputs: ...

    def load(self, item: Item) -> Inputs:
        return self.preprocess(self.load_raw(item))

    def feature_ranges(self) -> tuple[np.ndarray, np.ndarray] | None:
        return None


class ImageSource(DataSource):
    kind = RawKind.IMAGE

    def __init__(self, config: DataConfig, inputs: list[TensorSig]) -> None:
        super().__init__(config, inputs)
        sig = self.primary
        shape = sig.shape
        layout = config.layout
        if layout == "auto":
            layout = "nhwc" if len(shape) == 4 and shape[-1] in (1, 3) else "nchw"
        self.layout = layout
        if config.image_size is not None:
            self.size = config.image_size
        else:
            dims = shape[2:4] if layout == "nchw" else shape[1:3]
            if len(dims) != 2 or not all(isinstance(d, int) and d > 0 for d in dims):
                raise DataError("cannot infer the image size from the model; use --image-size")
            self.size = (int(cast(int, dims[0])), int(cast(int, dims[1])))
        channel_dim = shape[1] if layout == "nchw" else shape[-1]
        self.channels = 1 if channel_dim == 1 else 3

    def items(self) -> list[Item]:
        return [
            Item(id=_rel_id(self.root, p), label=_label_for(self.root, p), source=str(p))
            for p in _files(self.root, IMAGE_EXTS)
        ]

    def load_raw(self, item: Item) -> Image.Image:
        with Image.open(item.source) as img:
            return img.convert("RGB")

    def preprocess(self, raw: Raw) -> Inputs:
        if not isinstance(raw, Image.Image):
            raise TypeError("image source expects a PIL image")
        cfg = self.config
        height, width = self.size
        img = raw.convert("RGB")
        if img.size != (width, height):
            img = img.resize((width, height), _RESAMPLE[cfg.resample])
        arr: np.ndarray = np.asarray(img, dtype=np.float32) * np.float32(cfg.scale)
        if cfg.channel_order == "bgr":
            arr = arr[..., ::-1]
        arr = (arr - np.asarray(cfg.mean, np.float32)) / np.asarray(cfg.std, np.float32)
        if self.channels == 1:
            arr = arr.mean(axis=-1, keepdims=True)
        if self.layout == "nchw":
            arr = arr.transpose(2, 0, 1)
        sig = self.primary
        return {sig.name: np.ascontiguousarray(arr[None, ...]).astype(sig.dtype)}


class AudioSource(DataSource):
    kind = RawKind.AUDIO

    def __init__(self, config: DataConfig, inputs: list[TensorSig]) -> None:
        super().__init__(config, inputs)
        sig = self.primary
        last = sig.shape[-1] if sig.shape else None
        self.length = config.audio_length or (last if isinstance(last, int) and last > 0 else None)

    def items(self) -> list[Item]:
        return [
            Item(id=_rel_id(self.root, p), label=_label_for(self.root, p), source=str(p))
            for p in _files(self.root, AUDIO_EXTS)
        ]

    def load_raw(self, item: Item) -> AudioClip:
        data, rate = soundfile.read(item.source, dtype="float32", always_2d=True)
        mono = np.asarray(data, dtype=np.float32).mean(axis=1)
        return AudioClip(samples=mono, sample_rate=int(rate))

    def preprocess(self, raw: Raw) -> Inputs:
        if not isinstance(raw, AudioClip):
            raise TypeError("audio source expects an AudioClip")
        samples = resample(raw.samples, raw.sample_rate, self.config.sample_rate)
        if self.length is not None:
            if samples.shape[0] >= self.length:
                samples = samples[: self.length]
            else:
                samples = np.pad(samples, (0, self.length - samples.shape[0]))
        sig = self.primary
        rank = max(len(sig.shape), 2)
        arr = samples.reshape((1,) * (rank - 1) + (-1,))
        return {sig.name: np.ascontiguousarray(arr).astype(sig.dtype)}


def resample(samples: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out:
        return samples.astype(np.float32)
    g = math.gcd(rate_in, rate_out)
    out = signal.resample_poly(samples, rate_out // g, rate_in // g)
    return np.asarray(out, dtype=np.float32)


def _with_batch(sig: TensorSig, arr: np.ndarray) -> np.ndarray:
    if sig.shape and arr.ndim == len(sig.shape) - 1:
        arr = arr[None, ...]
    return np.ascontiguousarray(arr).astype(sig.dtype)


class NumpySource(DataSource):
    kind = RawKind.TENSOR

    def items(self) -> list[Item]:
        return [
            Item(id=_rel_id(self.root, p), label=_label_for(self.root, p), source=str(p))
            for p in _files(self.root, NUMPY_EXTS)
        ]

    def load_raw(self, item: Item) -> dict[str, np.ndarray]:
        path = Path(item.source)
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as npz:
                arrays = {k: np.asarray(npz[k]) for k in npz.files}
            names = {s.name for s in self.inputs}
            if set(arrays) <= names:
                return arrays
            if len(arrays) == 1:
                return {self.primary.name: next(iter(arrays.values()))}
            raise DataError(f"{path}: keys {sorted(arrays)} do not match inputs {sorted(names)}")
        return {self.primary.name: np.load(path, allow_pickle=False)}

    def preprocess(self, raw: Raw) -> Inputs:
        if not isinstance(raw, dict):
            raise TypeError("numpy source expects a dict of arrays")
        sigs = {s.name: s for s in self.inputs}
        return {name: _with_batch(sigs[name], arr) for name, arr in raw.items()}


class TabularSource(DataSource):
    kind = RawKind.TABULAR

    def __init__(self, config: DataConfig, inputs: list[TensorSig]) -> None:
        super().__init__(config, inputs)
        files = _files(self.root, TABULAR_EXTS)
        if not files:
            raise DataError(f"no CSV or Parquet files under {self.root}")
        frames: list[tuple[Path, pl.DataFrame]] = []
        for f in files:
            df = pl.read_parquet(f) if f.suffix.lower() == ".parquet" else pl.read_csv(f)
            frames.append((f, df))
        first = frames[0][1]
        if config.feature_columns:
            features = list(config.feature_columns)
        else:
            features = [
                c
                for c, dtype in first.schema.items()
                if dtype.is_numeric() and c != config.label_column
            ]
        if not features:
            raise DataError("no numeric feature columns found; use --features")
        self.features = features
        self._rows: dict[str, tuple[np.ndarray, str | None]] = {}
        for path, df in frames:
            values = df.select(features).to_numpy().astype(np.float64)
            labels = (
                [str(v) for v in df[config.label_column].to_list()]
                if config.label_column and config.label_column in df.columns
                else [None] * df.height
            )
            name = _rel_id(self.root, path)
            for i in range(df.height):
                self._rows[f"{name}#{i}"] = (values[i], labels[i])
        all_values = np.stack([v for v, _ in self._rows.values()])
        self._ranges = (all_values.min(axis=0), all_values.max(axis=0))

    def items(self) -> list[Item]:
        return [Item(id=key, label=label, source=key) for key, (_, label) in self._rows.items()]

    def load_raw(self, item: Item) -> np.ndarray:
        return self._rows[item.source][0].copy()

    def preprocess(self, raw: Raw) -> Inputs:
        if not isinstance(raw, np.ndarray):
            raise TypeError("tabular source expects a feature vector")
        sig = self.primary
        rank = max(len(sig.shape), 2)
        arr = raw.reshape((1,) * (rank - 1) + (-1,))
        return {sig.name: np.ascontiguousarray(arr).astype(sig.dtype)}

    def feature_ranges(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ranges


HookFn = Callable[[Path], object]


class HookSource(DataSource):
    """Every file under the data path is passed to a user function returning model inputs."""

    kind = RawKind.TENSOR

    def __init__(self, config: DataConfig, inputs: list[TensorSig]) -> None:
        super().__init__(config, inputs)
        if not config.hook or ":" not in config.hook:
            raise DataError("--hook must look like path/to/file.py:function")
        file_part, func_name = config.hook.rsplit(":", 1)
        hook_path = Path(file_part).resolve()
        spec = importlib.util.spec_from_file_location(f"picasso_hook_{hook_path.stem}", hook_path)
        if spec is None or spec.loader is None:
            raise DataError(f"cannot import hook {hook_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fn = getattr(module, func_name, None)
        if not callable(fn):
            raise DataError(f"{hook_path} has no function {func_name!r}")
        self.fn: HookFn = fn
        self.hook_path = hook_path

    def items(self) -> list[Item]:
        files = (
            [self.root]
            if self.root.is_file()
            else sorted(
                p
                for p in self.root.rglob("*")
                if p.is_file()
                and not p.name.startswith(".")
                and p.resolve() != self.hook_path
                and "__pycache__" not in p.parts
            )
        )
        return [
            Item(id=_rel_id(self.root, p), label=_label_for(self.root, p), source=str(p))
            for p in files
        ]

    def load_raw(self, item: Item) -> dict[str, np.ndarray]:
        result = self.fn(Path(item.source))
        if isinstance(result, np.ndarray):
            return {self.primary.name: result}
        if isinstance(result, dict) and all(isinstance(v, np.ndarray) for v in result.values()):
            return {str(k): v for k, v in result.items()}
        raise DataError("the hook must return a numpy array or a dict of numpy arrays")

    def preprocess(self, raw: Raw) -> Inputs:
        if not isinstance(raw, dict):
            raise TypeError("hook source expects a dict of arrays")
        sigs = {s.name: s for s in self.inputs}
        unknown = set(raw) - set(sigs)
        if unknown:
            raise DataError(f"hook returned unknown inputs: {sorted(unknown)}")
        return {name: _with_batch(sigs[name], arr) for name, arr in raw.items()}


def detect_kind(config: DataConfig) -> str:
    if config.hook:
        return "hook"
    if config.kind != "auto":
        return config.kind
    root = config.path
    counts = {
        "images": len(_files(root, IMAGE_EXTS)),
        "audio": len(_files(root, AUDIO_EXTS)),
        "numpy": len(_files(root, NUMPY_EXTS)),
        "tabular": len(_files(root, TABULAR_EXTS)),
    }
    kind, count = max(counts.items(), key=lambda kv: kv[1])
    if count == 0:
        raise DataError(f"no supported data files under {root}")
    return kind


def open_source(config: DataConfig, inputs: list[TensorSig]) -> DataSource:
    kind = detect_kind(config)
    sources: dict[str, type[DataSource]] = {
        "images": ImageSource,
        "audio": AudioSource,
        "numpy": NumpySource,
        "tabular": TabularSource,
        "hook": HookSource,
    }
    return sources[kind](config, inputs)
