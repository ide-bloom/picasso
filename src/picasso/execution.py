"""Running model variants on engines for a run: variant building, sessions and outputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from picasso.engines.client import WorkerClient, WorkerPool
from picasso.engines.protocol import LoadResult, Provenance, RunSample, SessionSpec
from picasso.engines.registry import get_engine
from picasso.run import ConfigSpec, Run
from picasso.variants.build import build_variant

Inputs = dict[str, np.ndarray]
Log = Callable[[str], None]

CHUNK = 64


def quiet(_: str) -> None:
    return None


class Executor:
    """Builds variants and keeps sessions open across the steps of one command."""

    def __init__(self, run: Run, pool: WorkerPool, log: Log = quiet) -> None:
        self.run = run
        self.pool = pool
        self.log = log
        self._calibration: list[Inputs] | None = None
        self._sessions: dict[tuple[str, str, str], tuple[WorkerClient, LoadResult]] = {}

    def calibration(self) -> list[Inputs]:
        # Only the dev split calibrates, so repair's held-out verification stays unseen.
        if self._calibration is None:
            self._calibration = [self.run.load_inputs(s.key) for s in self.run.samples("dev")]
            if not self._calibration:
                self._calibration = [self.run.load_inputs(s.key) for s in self.run.samples()]
        return self._calibration

    def variant(self, config: ConfigSpec, out_dir: Path | None = None) -> Path:
        return build_variant(
            self.run.model_path,
            config.recipe,
            out_dir or self.run.variants_dir,
            self.calibration() if config.recipe.precision == "int8" else (),
            seed=self.run.manifest.seed,
        )

    @staticmethod
    def session_spec(config: ConfigSpec, optimized_model_path: Path | None = None) -> SessionSpec:
        spec = get_engine(config.engine)
        return SessionSpec(
            graph_optimization_level=config.opt_level,
            provider_options={**spec.provider_options, **config.provider_options},
            config_entries=dict(config.config_entries),
            optimized_model_path=str(optimized_model_path) if optimized_model_path else None,
        )

    def session(
        self,
        config: ConfigSpec,
        model_path: Path | None = None,
        *,
        optimized_model_path: Path | None = None,
        cache: bool = True,
    ) -> tuple[WorkerClient, LoadResult]:
        model = model_path or self.variant(config)
        key = (config.model_dump_json(), str(model), str(optimized_model_path or ""))
        if cache and key in self._sessions:
            client, loaded = self._sessions[key]
            if client.alive:
                return client, loaded
        client = self.pool.get(get_engine(config.engine))
        loaded = client.load(
            model, config.precision, self.session_spec(config, optimized_model_path)
        )
        if cache:
            self._sessions[key] = (client, loaded)
        return client, loaded

    def release(self, client: WorkerClient, loaded: LoadResult) -> None:
        for key, value in list(self._sessions.items()):
            if value[1].session_id == loaded.session_id and value[0] is client:
                del self._sessions[key]
        if client.alive:
            client.unload(loaded.session_id)

    def run_dataset(
        self,
        config: ConfigSpec,
        keys: Sequence[str],
        repeat: int = 0,
        model_path: Path | None = None,
    ) -> tuple[Provenance, float]:
        """Run the stored inputs for ``keys`` and record outputs under the run directory."""
        client, loaded = self.session(config, model_path)
        out_dir = self.run.output_dir(config.id, repeat)
        out_dir.mkdir(parents=True, exist_ok=True)
        index: dict[str, dict[str, str]] = {}
        latencies: list[float] = []
        provenance = loaded.provenance
        for start in range(0, len(keys), CHUNK):
            chunk = keys[start : start + CHUNK]
            samples = [RunSample(sample_id=k, inputs=self.run.input_paths(k)) for k in chunk]
            result = client.run_files(loaded.session_id, samples, out_dir)
            index.update(result.outputs)
            latencies.extend(result.latency_ms.values())
            provenance = result.provenance
        self.run.save_output_index(config.id, repeat, index)
        return provenance, float(np.mean(latencies)) if latencies else 0.0

    def run_arrays(
        self, config: ConfigSpec, batch: Sequence[Inputs], model_path: Path | None = None
    ) -> list[dict[str, np.ndarray]]:
        client, loaded = self.session(config, model_path)
        results: list[dict[str, np.ndarray]] = []
        for start in range(0, len(batch), CHUNK):
            results.extend(client.run_arrays(loaded.session_id, batch[start : start + CHUNK]))
        return results
