"""Gradient-free optimizers over the unit hypercube: CMA-ES and budgeted random search.

NPU engines expose no gradients, so the search only ever asks for objective values.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np


class Optimizer(ABC):
    @abstractmethod
    def ask(self) -> list[np.ndarray]: ...

    @abstractmethod
    def tell(self, xs: list[np.ndarray], fs: list[float]) -> None: ...


class RandomSearch(Optimizer):
    """Uniform samples in a box around the start point that widens as the search goes on."""

    def __init__(self, x0: np.ndarray, rng: np.random.Generator, popsize: int = 8) -> None:
        self.x0 = np.asarray(x0, dtype=np.float64)
        self.rng = rng
        self.popsize = popsize
        self.radius = 0.25

    def ask(self) -> list[np.ndarray]:
        lo = np.clip(self.x0 - self.radius, 0, 1)
        hi = np.clip(self.x0 + self.radius, 0, 1)
        return [self.rng.uniform(lo, hi) for _ in range(self.popsize)]

    def tell(self, xs: list[np.ndarray], fs: list[float]) -> None:
        self.radius = min(1.0, self.radius * 1.5)


class CMAES(Optimizer):
    """(mu/mu_w, lambda)-CMA-ES following Hansen's tutorial, with box clipping to [0, 1]."""

    def __init__(
        self,
        x0: np.ndarray,
        rng: np.random.Generator,
        sigma0: float = 0.2,
        popsize: int | None = None,
    ) -> None:
        n = int(np.asarray(x0).size)
        self.n = n
        self.rng = rng
        self.mean = np.asarray(x0, dtype=np.float64).copy()
        self.sigma = sigma0
        self.lam = popsize or 4 + int(3 * math.log(max(n, 1)))
        self.mu = self.lam // 2
        weights = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        self.mueff = 1.0 / float(np.sum(self.weights**2))
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff)
        )
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.generation = 0
        self._z: list[np.ndarray] = []

    def ask(self) -> list[np.ndarray]:
        self._z = [self.rng.standard_normal(self.n) for _ in range(self.lam)]
        return [
            np.clip(self.mean + self.sigma * (self.B @ (self.D * z)), 0.0, 1.0) for z in self._z
        ]

    def tell(self, xs: list[np.ndarray], fs: list[float]) -> None:
        order = np.argsort(fs, kind="stable")[: self.mu]
        selected = np.stack([xs[i] for i in order])
        old_mean = self.mean
        self.mean = self.weights @ selected
        y = (self.mean - old_mean) / self.sigma
        inv_sqrt_c = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (
            inv_sqrt_c @ y
        )
        self.generation += 1
        hsig = float(
            np.linalg.norm(self.ps)
            / math.sqrt(1 - (1 - self.cs) ** (2 * self.generation))
            / self.chi_n
            < 1.4 + 2 / (self.n + 1)
        )
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(
            self.cc * (2 - self.cc) * self.mueff
        ) * y
        artmp = (selected - old_mean) / self.sigma
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
            + self.cmu * (artmp.T @ np.diag(self.weights) @ artmp)
        )
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chi_n - 1))
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        eigvals, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.clip(eigvals, 1e-12, None))


def make_optimizer(
    name: str, x0: np.ndarray, rng: np.random.Generator, popsize: int | None = None
) -> Optimizer:
    if name == "cmaes":
        return CMAES(x0, rng, popsize=popsize)
    if name == "random":
        return RandomSearch(x0, rng, popsize=popsize or 8)
    raise ValueError(f"unknown optimizer {name!r} (use cmaes or random)")
