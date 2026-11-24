"""The run directory: manifest, sampled inputs, per-config outputs and step results."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from picasso import __version__
from picasso._util import read_json, safe_name, sha256_file, write_json, write_model_json
from picasso.adapters import Outputs, TaskConfig
from picasso.data.config import DataConfig
from picasso.engines.protocol import OptLevel
from picasso.environment import EnvironmentInfo
from picasso.variants.recipe import Precision, VariantRecipe

Split = Literal["dev", "holdout"]


class ConfigSpec(BaseModel):
    """One engine + model variant + session option combination."""

    id: str
    engine: str
    precision: Precision
    opt_level: OptLevel = "all"
    recipe: VariantRecipe = Field(default_factory=VariantRecipe)
    provider_options: dict[str, str] = Field(default_factory=dict)
    config_entries: dict[str, str] = Field(default_factory=dict)

    @staticmethod
    def make_id(engine: str, precision: str, opt_level: str = "all") -> str:
        return f"{engine}-{precision}" + ("" if opt_level == "all" else f"-opt{opt_level}")


class SampleRecord(BaseModel):
    key: str
    id: str
    label: str | None
    split: Split
    source: str


class RunManifest(BaseModel):
    picasso_version: str = __version__
    created: str
    model_name: str
    model_sha256: str
    task: TaskConfig
    data: DataConfig
    data_kind: str
    seed: int
    reference: str
    configs: list[ConfigSpec]
    samples: list[SampleRecord]
    environment: EnvironmentInfo


class Run:
    MANIFEST = "run.json"

    def __init__(self, path: Path, manifest: RunManifest) -> None:
        self.path = path
        self.manifest = manifest

    # -- creation and loading -------------------------------------------------------------

    @classmethod
    def create(
        cls, root: Path, model: Path, manifest_fields: dict[str, object], name: str | None = None
    ) -> Run:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        base = root / (name or f"{stamp}-{safe_name(model.stem, 40)}")
        path = base
        suffix = 1
        while path.exists():
            suffix += 1
            path = base.with_name(f"{base.name}-{suffix}")
        path.mkdir(parents=True)
        # The run keeps its own copy of the model so later steps never read a file that
        # changed after the audit.
        shutil.copyfile(model, path / "model.onnx")
        manifest = RunManifest.model_validate(
            {
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "model_name": model.name,
                "model_sha256": sha256_file(model),
                **manifest_fields,
            }
        )
        run = cls(path, manifest)
        run.save()
        return run

    @classmethod
    def load(cls, path: Path) -> Run:
        manifest_path = path / cls.MANIFEST
        if not manifest_path.exists():
            raise FileNotFoundError(f"{path} is not a Picasso run (no {cls.MANIFEST})")
        return cls(path, RunManifest.model_validate(read_json(manifest_path)))

    def save(self) -> None:
        write_model_json(self.path / self.MANIFEST, self.manifest)

    # -- layout ---------------------------------------------------------------------------

    @property
    def model_path(self) -> Path:
        return self.path / "model.onnx"

    @property
    def variants_dir(self) -> Path:
        return self.path / "variants"

    @property
    def scratch(self) -> Path:
        return self.path / "scratch"

    def input_dir(self, key: str) -> Path:
        return self.path / "inputs" / key

    def output_dir(self, config_id: str, repeat: int = 0) -> Path:
        return self.path / "outputs" / config_id / f"r{repeat}"

    def config(self, config_id: str) -> ConfigSpec:
        for c in self.manifest.configs:
            if c.id == config_id:
                return c
        known = ", ".join(c.id for c in self.manifest.configs)
        raise KeyError(f"no config {config_id!r} in this run (have: {known})")

    def sample(self, ref: str) -> SampleRecord:
        for s in self.manifest.samples:
            if ref in (s.key, s.id):
                return s
        raise KeyError(f"no sample {ref!r} in this run")

    def samples(self, split: Split | None = None) -> list[SampleRecord]:
        return [s for s in self.manifest.samples if split is None or s.split == split]

    # -- tensors --------------------------------------------------------------------------

    def save_inputs(self, key: str, inputs: dict[str, np.ndarray]) -> dict[str, str]:
        folder = self.input_dir(key)
        folder.mkdir(parents=True, exist_ok=True)
        index: dict[str, str] = {}
        for i, (name, value) in enumerate(inputs.items()):
            fname = f"{i:03d}_{safe_name(name)}.npy"
            np.save(folder / fname, value, allow_pickle=False)
            index[name] = fname
        write_json(folder / "index.json", index)
        return {name: str(folder / fname) for name, fname in index.items()}

    def input_paths(self, key: str) -> dict[str, str]:
        folder = self.input_dir(key)
        index: dict[str, str] = read_json(folder / "index.json")
        return {name: str(folder / fname) for name, fname in index.items()}

    def load_inputs(self, key: str) -> dict[str, np.ndarray]:
        return {
            name: np.load(path, allow_pickle=False) for name, path in self.input_paths(key).items()
        }

    def save_output_index(
        self, config_id: str, repeat: int, index: dict[str, dict[str, str]]
    ) -> None:
        folder = self.output_dir(config_id, repeat)
        rel = {
            key: {name: str(Path(p).relative_to(folder)) for name, p in outs.items()}
            for key, outs in index.items()
        }
        write_json(folder / "index.json", rel)

    def has_outputs(self, config_id: str, repeat: int = 0) -> bool:
        return (self.output_dir(config_id, repeat) / "index.json").exists()

    def load_outputs(
        self, config_id: str, keys: list[str] | None = None, repeat: int = 0
    ) -> list[Outputs]:
        folder = self.output_dir(config_id, repeat)
        index: dict[str, dict[str, str]] = read_json(folder / "index.json")
        wanted = keys if keys is not None else [s.key for s in self.manifest.samples]
        return [
            {name: np.load(folder / rel, allow_pickle=False) for name, rel in index[key].items()}
            for key in wanted
        ]
