"""Isolated engine environments: one virtual environment per ONNX Runtime package.

Provider packages (onnxruntime, onnxruntime-directml, onnxruntime-qnn, ...) all install the
same ``onnxruntime`` import name and overwrite each other, so each engine gets its own
environment and its own worker process.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from picasso._util import read_json, write_model_json
from picasso.engines.registry import EngineSpec, platform_supported

ENGINE_MARKER = "picasso-engine.json"
WINML_EXE = "picasso-winml.exe" if sys.platform == "win32" else "picasso-winml"


class EngineInstall(BaseModel):
    engine: str
    package: str
    version: str | None
    python: str
    installed_at: str


class EngineEnvironmentError(RuntimeError):
    """Creating or locating an engine environment failed."""


def default_engines_dir() -> Path:
    override = os.environ.get("PICASSO_ENGINES_DIR")
    return Path(override) if override else Path.cwd() / ".engines"


def _venv_python(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


class EnvironmentManager:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_engines_dir()).resolve()

    def env_dir(self, spec: EngineSpec) -> Path:
        return self.root / spec.name

    def installed(self, spec: EngineSpec) -> EngineInstall | None:
        marker = self.env_dir(spec) / ENGINE_MARKER
        if not marker.exists():
            return None
        install = EngineInstall.model_validate(read_json(marker))
        return install if Path(install.python).exists() else None

    def interpreter(self, spec: EngineSpec) -> Path | None:
        """The Python interpreter that hosts this engine's worker, if any."""
        if spec.kind != "ort-python":
            return None
        install = self.installed(spec)
        if install is not None:
            return Path(install.python)
        if spec.name == "vitisai":
            override = os.environ.get("PICASSO_VITISAI_PYTHON")
            return Path(override) if override and Path(override).exists() else None
        if spec.name == "cpu":
            # The core already depends on the CPU onnxruntime package for quantization, so
            # the host interpreter can serve the CPU engine until an isolated one exists.
            return Path(sys.executable)
        return None

    def winml_worker(self) -> Path | None:
        override = os.environ.get("PICASSO_WINML_WORKER")
        if override:
            return Path(override) if Path(override).exists() else None
        candidate = self.root / "winml" / WINML_EXE
        return candidate if candidate.exists() else None

    def install(
        self, spec: EngineSpec, version: str | None = None, *, python: str | None = None
    ) -> EngineInstall:
        ok, reason = platform_supported(spec)
        if not ok:
            raise EngineEnvironmentError(f"{spec.name}: {reason}")
        if spec.kind == "winml":
            raise EngineEnvironmentError("use install_winml() for Windows ML engines")
        if spec.package is None:
            raise EngineEnvironmentError(spec.install_hint or f"{spec.name} cannot be installed")
        env_dir = self.env_dir(spec)
        requirement = f"{spec.package}=={version}" if version else spec.package
        py_version = python or f"{sys.version_info.major}.{sys.version_info.minor}"
        uv = shutil.which("uv")
        env_dir.parent.mkdir(parents=True, exist_ok=True)
        if uv:
            self._run([uv, "venv", "--allow-existing", "--python", py_version, str(env_dir)])
            interpreter = _venv_python(env_dir)
            self._run(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(interpreter),
                    "--upgrade",
                    "numpy",
                    "pydantic",
                    requirement,
                ]
            )
        else:
            self._run([sys.executable, "-m", "venv", str(env_dir)])
            interpreter = _venv_python(env_dir)
            self._run(
                [str(interpreter), "-m", "pip", "install", "-U", "numpy", "pydantic", requirement]
            )
        probe = subprocess.run(
            [str(interpreter), "-I", "-c", "import onnxruntime; print(onnxruntime.__version__)"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            raise EngineEnvironmentError(f"onnxruntime import failed in {env_dir}:\n{probe.stderr}")
        install = EngineInstall(
            engine=spec.name,
            package=spec.package,
            version=probe.stdout.strip() or version,
            python=str(interpreter),
            installed_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        write_model_json(env_dir / ENGINE_MARKER, install)
        return install

    def install_winml(self, source_dir: Path) -> Path:
        """Publish the C# Windows ML worker from source into the engines directory."""
        if os.name != "nt":
            raise EngineEnvironmentError("the Windows ML worker only runs on Windows")
        dotnet = shutil.which("dotnet")
        if dotnet is None:
            raise EngineEnvironmentError(
                "the .NET 10 SDK is required to build the Windows ML worker"
            )
        project = source_dir / "src" / "Picasso.WinML" / "Picasso.WinML.csproj"
        if not project.exists():
            raise EngineEnvironmentError(f"Windows ML worker project not found at {project}")
        out = self.root / "winml"
        from picasso.engines.registry import host_arch

        rid = "win-arm64" if host_arch() == "arm64" else "win-x64"
        self._run([dotnet, "publish", str(project), "-c", "Release", "-r", rid, "-o", str(out)])
        exe = out / WINML_EXE
        if not exe.exists():
            raise EngineEnvironmentError(f"build finished but {exe} is missing")
        return exe

    @staticmethod
    def _run(cmd: list[str]) -> None:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise EngineEnvironmentError(
                f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
            )
