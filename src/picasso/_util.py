"""Small shared helpers: JSON persistence, hashing and deterministic seeding."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str, max_len: int = 80) -> str:
    """Turn an arbitrary tensor or sample name into a portable file name."""
    cleaned = _SAFE.sub("_", name).strip("._") or "t"
    if len(cleaned) > max_len:
        # Keep names unique after truncation by appending a short digest.
        digest = hashlib.sha256(name.encode()).hexdigest()[:8]
        cleaned = f"{cleaned[: max_len - 9]}_{digest}"
    return cleaned


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(text: str) -> int:
    """A process-independent 32-bit hash (Python's hash() is salted per process)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def derive_seed(seed: int, *parts: str) -> int:
    return stable_hash(":".join([str(seed), *parts]))


def write_text_atomic(path: Path, text: str) -> None:
    # Write-then-rename so an interrupted run never leaves a truncated JSON file behind.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_model_json(path: Path, model: BaseModel) -> None:
    write_text_atomic(path, model.model_dump_json(indent=2))


def write_json(path: Path, data: Any) -> None:
    write_text_atomic(path, json.dumps(data, indent=2, sort_keys=True))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
