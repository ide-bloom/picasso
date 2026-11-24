"""Realistic, parameterized transforms used by perturbation search.

Every transform is bounded to changes a real capture pipeline produces (exposure, JPEG
re-encoding, rescaling, small framing changes, sensor noise, gain, resampling, measurement
jitter), so a flip found with them is a plausible field input rather than an adversarial one.
Parameters are stored with each flip and replaying them reproduces the input bit-for-bit.
"""

from __future__ import annotations

import io
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance

from picasso.data.loaders import AudioClip, DataSource, Raw, RawKind, resample

ParamValue = float | int | str
Params = dict[str, dict[str, ParamValue]]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    low: float
    high: float
    identity: float
    kind: Literal["float", "int", "choice"] = "float"
    choices: tuple[str, ...] = ()

    def decode(self, u: float) -> ParamValue:
        u = float(np.clip(u, 0.0, 1.0))
        if self.kind == "choice":
            return self.choices[min(int(u * len(self.choices)), len(self.choices) - 1)]
        value = self.low + u * (self.high - self.low)
        # Snap values within a hair of the identity so the search's start point is an
        # exact no-op rather than a rounding-level perturbation.
        if abs(value - self.identity) <= 1e-6 * (self.high - self.low):
            value = self.identity
        if self.kind == "int":
            return round(value)
        return float(value)

    def identity_u(self) -> float:
        if self.kind == "choice":
            return 0.0
        return (self.identity - self.low) / (self.high - self.low)


class Transform(ABC):
    name: str
    kind: RawKind

    @abstractmethod
    def params(self, source: DataSource) -> list[ParamSpec]: ...

    @abstractmethod
    def apply(
        self,
        raw: Raw,
        values: dict[str, ParamValue],
        rng: np.random.Generator,
        source: DataSource,
    ) -> Raw: ...


def _img(raw: Raw) -> Image.Image:
    if not isinstance(raw, Image.Image):
        raise TypeError("image transform applied to non-image data")
    return raw


def _num(value: ParamValue) -> float:
    if isinstance(value, str):
        raise TypeError("expected a numeric parameter")
    return float(value)


class Brightness(Transform):
    name, kind = "brightness", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("factor", 0.8, 1.2, 1.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        f = _num(values["factor"])
        return _img(raw) if f == 1.0 else ImageEnhance.Brightness(_img(raw)).enhance(f)


class Contrast(Transform):
    name, kind = "contrast", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("factor", 0.8, 1.2, 1.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        f = _num(values["factor"])
        return _img(raw) if f == 1.0 else ImageEnhance.Contrast(_img(raw)).enhance(f)


class Gamma(Transform):
    name, kind = "gamma", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("gamma", 0.8, 1.25, 1.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        g = _num(values["gamma"])
        if g == 1.0:
            return _img(raw)
        arr = np.asarray(_img(raw), dtype=np.float64) / 255.0
        out = np.clip(np.round(255.0 * arr**g), 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGB")


class Jpeg(Transform):
    name, kind = "jpeg", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        # Quality 100 is treated as "not re-encoded" so the identity is an exact no-op.
        return [ParamSpec("quality", 30, 100, 100, kind="int")]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        q = int(_num(values["quality"]))
        if q >= 100:
            return _img(raw)
        buf = io.BytesIO()
        _img(raw).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as reopened:
            return reopened.convert("RGB")


_METHODS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


class Resize(Transform):
    """Downscale then upscale back: the resolution loss of a lower-resolution camera."""

    name, kind = "resize", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [
            ParamSpec("scale", 0.5, 1.0, 1.0),
            ParamSpec("method", 0, 1, 0, kind="choice", choices=tuple(_METHODS)),
        ]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        img = _img(raw)
        scale = _num(values["scale"])
        if scale >= 1.0:
            return img
        method = _METHODS[str(values["method"])]
        w, h = img.size
        small = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), method)
        return small.resize((w, h), method)


class Crop(Transform):
    name, kind = "crop", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("fraction", 0.0, 0.1, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        img = _img(raw)
        frac = _num(values["fraction"])
        w, h = img.size
        dx, dy = round(w * frac / 2), round(h * frac / 2)
        if dx == 0 and dy == 0:
            return img
        box = (dx, dy, max(dx + 1, w - dx), max(dy + 1, h - dy))
        return img.crop(box).resize((w, h), Image.Resampling.BILINEAR)


class Shift(Transform):
    name, kind = "shift", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("dx", -0.05, 0.05, 0.0), ParamSpec("dy", -0.05, 0.05, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        img = _img(raw)
        w, h = img.size
        sx, sy = round(_num(values["dx"]) * w), round(_num(values["dy"]) * h)
        if sx == 0 and sy == 0:
            return img
        arr = np.asarray(img)
        # Edge replication instead of black borders: a reframed shot, not a pasted one.
        padded = np.pad(arr, ((abs(sy), abs(sy)), (abs(sx), abs(sx)), (0, 0)), mode="edge")
        y0, x0 = abs(sy) - sy, abs(sx) - sx
        return Image.fromarray(np.ascontiguousarray(padded[y0 : y0 + h, x0 : x0 + w]), "RGB")


class SensorNoise(Transform):
    """Signal-dependent (shot) plus constant (read) noise, as produced by camera sensors."""

    name, kind = "noise", RawKind.IMAGE

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("sigma", 0.0, 0.03, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        sigma = _num(values["sigma"])
        img = _img(raw)
        if sigma <= 0.0:
            return img
        x = np.asarray(img, dtype=np.float64) / 255.0
        std = np.sqrt(sigma**2 * x + (sigma / 2) ** 2)
        noisy = x + rng.standard_normal(x.shape) * std
        return Image.fromarray(np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8), "RGB")


def _clip(raw: Raw) -> AudioClip:
    if not isinstance(raw, AudioClip):
        raise TypeError("audio transform applied to non-audio data")
    return raw


class Gain(Transform):
    name, kind = "gain", RawKind.AUDIO

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("db", -6.0, 6.0, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        clip = _clip(raw)
        db = _num(values["db"])
        if db == 0.0:
            return clip
        out = np.clip(clip.samples * np.float32(10 ** (db / 20)), -1.0, 1.0)
        return AudioClip(out.astype(np.float32), clip.sample_rate)


class Resample(Transform):
    """Resample to a nearby rate and back: the artifacts of a mismatched capture rate."""

    name, kind = "resample", RawKind.AUDIO

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("factor", 0.9, 1.1, 1.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        clip = _clip(raw)
        factor = _num(values["factor"])
        other = round(clip.sample_rate * factor)
        if other == clip.sample_rate:
            return clip
        there = resample(clip.samples, clip.sample_rate, other)
        back = resample(there, other, clip.sample_rate)
        return AudioClip(back, clip.sample_rate)


class AudioNoise(Transform):
    name, kind = "noise", RawKind.AUDIO

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("level", 0.0, 0.05, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        clip = _clip(raw)
        level = _num(values["level"])
        if level <= 0.0:
            return clip
        rms = float(np.sqrt(np.mean(clip.samples.astype(np.float64) ** 2))) or 1e-3
        noise = rng.standard_normal(clip.samples.shape) * level * rms
        return AudioClip((clip.samples + noise).astype(np.float32), clip.sample_rate)


class Jitter(Transform):
    """Per-feature jitter of up to 5% of each feature's observed range, clipped to it."""

    name, kind = "jitter", RawKind.TABULAR
    amount = 0.05

    def params(self, source: DataSource) -> list[ParamSpec]:
        ranges = source.feature_ranges()
        count = 0 if ranges is None else int(ranges[0].shape[0])
        return [ParamSpec(f"f{i}", -1.0, 1.0, 0.0) for i in range(count)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        if not isinstance(raw, np.ndarray):
            raise TypeError("jitter applies to tabular rows")
        ranges = source.feature_ranges()
        if ranges is None:
            return raw
        low, high = ranges
        delta = np.array([_num(values[f"f{i}"]) for i in range(raw.shape[0])])
        return np.asarray(np.clip(raw + delta * self.amount * (high - low), low, high))


def _tensors(raw: Raw) -> dict[str, np.ndarray]:
    if not isinstance(raw, dict):
        raise TypeError("tensor transform applied to non-tensor data")
    return raw


class TensorNoise(Transform):
    name, kind = "noise", RawKind.TENSOR

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("level", 0.0, 0.02, 0.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        level = _num(values["level"])
        arrays = _tensors(raw)
        if level <= 0.0:
            return arrays
        out: dict[str, np.ndarray] = {}
        for name, arr in arrays.items():
            if np.issubdtype(arr.dtype, np.floating):
                std = float(arr.astype(np.float64).std()) or 1.0
                noise = rng.standard_normal(arr.shape) * level * std
                out[name] = (arr + noise).astype(arr.dtype)
            else:
                out[name] = arr
        return out


class TensorScale(Transform):
    name, kind = "scale", RawKind.TENSOR

    def params(self, source: DataSource) -> list[ParamSpec]:
        return [ParamSpec("factor", 0.95, 1.05, 1.0)]

    def apply(
        self, raw: Raw, values: dict[str, ParamValue], rng: np.random.Generator, source: DataSource
    ) -> Raw:
        f = _num(values["factor"])
        arrays = _tensors(raw)
        return {
            k: (v * f).astype(v.dtype) if np.issubdtype(v.dtype, np.floating) else v
            for k, v in arrays.items()
        }


TRANSFORMS: dict[RawKind, dict[str, Transform]] = {}
for _t in (
    Brightness(),
    Contrast(),
    Gamma(),
    Jpeg(),
    Resize(),
    Crop(),
    Shift(),
    SensorNoise(),
    Gain(),
    Resample(),
    AudioNoise(),
    Jitter(),
    TensorNoise(),
    TensorScale(),
):
    TRANSFORMS.setdefault(_t.kind, {})[_t.name] = _t


def available_transforms(kind: RawKind) -> list[str]:
    return list(TRANSFORMS.get(kind, {}))


class TransformChain:
    """An ordered list of transforms whose parameters live in the unit hypercube."""

    def __init__(self, source: DataSource, names: Sequence[str] | None = None) -> None:
        registry = TRANSFORMS.get(source.kind, {})
        chosen = list(names) if names else list(registry)
        unknown = [n for n in chosen if n not in registry]
        if unknown:
            raise ValueError(
                f"transforms {unknown} do not apply to {source.kind} data "
                f"(available: {', '.join(registry)})"
            )
        self.source = source
        self.transforms = [registry[n] for n in chosen]
        self.specs: list[tuple[Transform, ParamSpec]] = [
            (t, p) for t in self.transforms for p in t.params(source)
        ]

    @property
    def dim(self) -> int:
        return len(self.specs)

    def identity(self) -> np.ndarray:
        return np.array([p.identity_u() for _, p in self.specs], dtype=np.float64)

    def decode(self, u: np.ndarray) -> Params:
        params: Params = {t.name: {} for t in self.transforms}
        for (t, spec), value in zip(self.specs, u, strict=True):
            params[t.name][spec.name] = spec.decode(float(value))
        return params

    def apply(self, raw: Raw, params: Params, noise_seed: int) -> Raw:
        rng = np.random.default_rng(noise_seed)
        out = raw
        for t in self.transforms:
            out = t.apply(out, params[t.name], rng, self.source)
        return out
