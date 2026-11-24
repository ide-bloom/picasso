"""Data configuration shared by audit, gate and flip search."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DataKind = Literal["auto", "images", "audio", "numpy", "tabular", "hook"]


class DataConfig(BaseModel):
    path: Path
    kind: DataKind = "auto"
    max_samples: int = Field(default=500, ge=1)
    seed: int = 0
    holdout_fraction: float = Field(default=0.3, ge=0.0, lt=1.0)
    input_name: str | None = None

    # Images
    image_size: tuple[int, int] | None = None  # (height, width); defaults to the model input
    layout: Literal["auto", "nchw", "nhwc"] = "auto"
    channel_order: Literal["rgb", "bgr"] = "rgb"
    scale: float = 1.0 / 255.0
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    resample: Literal["nearest", "bilinear", "bicubic", "lanczos"] = "bilinear"

    # Audio
    sample_rate: int = 16000
    audio_length: int | None = None  # samples; defaults to the model input length

    # Tabular
    feature_columns: list[str] | None = None
    label_column: str | None = None

    # Python preprocessing hook: "path/to/file.py:function"
    hook: str | None = None
