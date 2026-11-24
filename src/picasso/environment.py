"""Host environment details recorded with every run: OS build, CPU, GPUs, NPUs, drivers."""

from __future__ import annotations

import functools
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from picasso import __version__


class Device(BaseModel):
    kind: str  # cpu | gpu | npu
    name: str
    vendor: str | None = None
    driver_version: str | None = None


class EnvironmentInfo(BaseModel):
    picasso_version: str
    python_version: str
    os: str
    os_version: str
    os_build: str | None = None
    os_display_version: str | None = None
    machine: str
    devices: list[Device] = Field(default_factory=list)
    engines: dict[str, dict[str, str]] = Field(default_factory=dict)

    def driver_for(self, kind: str) -> str | None:
        for device in self.devices:
            if device.kind == kind and device.driver_version:
                return device.driver_version
        return None


_NPU_HINTS = ("npu", "neural", "ai boost", "hexagon", "ryzen ai", "ipu")

_PS_GPU = (
    "Get-CimInstance Win32_VideoController | "
    "Select-Object Name, DriverVersion, AdapterCompatibility | ConvertTo-Json -Compress"
)
_PS_NPU = (
    "Get-CimInstance Win32_PnPSignedDriver | Where-Object { $_.DeviceClass -eq "
    "'COMPUTEACCELERATOR' -or $_.DeviceName -match 'NPU|Neural|AI Boost|Hexagon' } | "
    "Select-Object DeviceName, DriverVersion, Manufacturer | ConvertTo-Json -Compress"
)


def _powershell_json(script: str) -> list[dict[str, object]]:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    text = proc.stdout.strip()
    if proc.returncode != 0 or not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        return [data]
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def _windows_cpu_name() -> str:
    try:
        import winreg

        key = winreg.OpenKey(  # type: ignore[attr-defined,unused-ignore]
            winreg.HKEY_LOCAL_MACHINE,  # type: ignore[attr-defined,unused-ignore]
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")  # type: ignore[attr-defined,unused-ignore]
        return str(value).strip()
    except OSError:
        return platform.processor()


def _windows_build() -> tuple[str | None, str | None]:
    try:
        import winreg

        key = winreg.OpenKey(  # type: ignore[attr-defined,unused-ignore]
            winreg.HKEY_LOCAL_MACHINE,  # type: ignore[attr-defined,unused-ignore]
            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
        )

        def get(name: str) -> str | None:
            try:
                return str(winreg.QueryValueEx(key, name)[0])  # type: ignore[attr-defined,unused-ignore]
            except OSError:
                return None

        build, ubr, display = get("CurrentBuildNumber"), get("UBR"), get("DisplayVersion")
        return (f"{build}.{ubr}" if build and ubr else build), display
    except OSError:
        return None, None


def _linux_cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def detect_devices() -> list[Device]:
    if os.name == "nt":
        devices = [Device(kind="cpu", name=_windows_cpu_name())]
        for gpu in _powershell_json(_PS_GPU):
            name = str(gpu.get("Name") or "")
            if not name or "basic display" in name.lower():
                continue
            devices.append(
                Device(
                    kind="gpu",
                    name=name,
                    vendor=str(gpu.get("AdapterCompatibility") or "") or None,
                    driver_version=str(gpu.get("DriverVersion") or "") or None,
                )
            )
        seen: set[str] = set()
        for npu in _powershell_json(_PS_NPU):
            name = str(npu.get("DeviceName") or "")
            if not name or name in seen or not any(h in name.lower() for h in _NPU_HINTS):
                continue
            seen.add(name)
            devices.append(
                Device(
                    kind="npu",
                    name=name,
                    vendor=str(npu.get("Manufacturer") or "") or None,
                    driver_version=str(npu.get("DriverVersion") or "") or None,
                )
            )
        return devices
    if platform.system() == "Linux":
        return [Device(kind="cpu", name=_linux_cpu_name())]
    return [Device(kind="cpu", name=platform.processor() or platform.machine())]


@functools.cache
def collect_environment() -> EnvironmentInfo:
    build, display = _windows_build() if sys.platform == "win32" else (None, None)
    return EnvironmentInfo(
        picasso_version=__version__,
        python_version=platform.python_version(),
        os=platform.system(),
        os_version=platform.version(),
        os_build=build,
        os_display_version=display,
        machine=platform.machine(),
        devices=detect_devices(),
    )
