"""Task adapters: classification, binary, regression, detection, embedding and generic."""

from __future__ import annotations

from picasso.adapters.base import (
    TASK_TYPES,
    Comparison,
    Outputs,
    TaskAdapter,
    TaskConfig,
    TaskType,
)
from picasso.adapters.binary import BinaryAdapter
from picasso.adapters.classification import ClassificationAdapter
from picasso.adapters.detection import DetectionAdapter
from picasso.adapters.embedding import EmbeddingAdapter
from picasso.adapters.generic import GenericAdapter
from picasso.adapters.regression import RegressionAdapter

_ADAPTERS: dict[str, type[TaskAdapter]] = {
    "classification": ClassificationAdapter,
    "binary": BinaryAdapter,
    "regression": RegressionAdapter,
    "detection": DetectionAdapter,
    "embedding": EmbeddingAdapter,
    "generic": GenericAdapter,
}


def make_adapter(config: TaskConfig) -> TaskAdapter:
    return _ADAPTERS[config.task](config)


__all__ = [
    "TASK_TYPES",
    "Comparison",
    "Outputs",
    "TaskAdapter",
    "TaskConfig",
    "TaskType",
    "make_adapter",
]
