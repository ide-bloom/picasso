"""Variant recipes: the exact, hashable description of how a model variant was produced."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field

Precision = Literal["fp32", "fp16", "int8"]
PRECISIONS: tuple[Precision, ...] = ("fp32", "fp16", "int8")
CalibrationMethodName = Literal["minmax", "entropy", "percentile"]


class QuantRecipe(BaseModel):
    calibrate_method: CalibrationMethodName = "minmax"
    per_channel: bool = False
    activation_symmetric: bool = False
    weight_symmetric: bool = True
    nodes_to_exclude: list[str] = Field(default_factory=list)
    op_types_to_exclude: list[str] = Field(default_factory=list)
    calibration_samples: int = Field(default=64, ge=1)
    percentile: float = 99.999


class VariantRecipe(BaseModel):
    precision: Precision = "fp32"
    quant: QuantRecipe | None = None
    fp16_node_block_list: list[str] = Field(default_factory=list)
    fp16_op_block_list: list[str] = Field(default_factory=list)

    def normalized(self) -> VariantRecipe:
        if self.precision == "int8" and self.quant is None:
            return self.model_copy(update={"quant": QuantRecipe()})
        if self.precision != "int8" and self.quant is not None:
            return self.model_copy(update={"quant": None})
        return self

    def key(self) -> str:
        payload = self.normalized().model_dump_json()
        return hashlib.sha256(payload.encode()).hexdigest()[:10]
