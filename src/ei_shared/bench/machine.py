"""Anonymous description of the machine a benchmark ran on.

Only hardware and software facts are recorded: no host name, user name or paths,
so that result files can be shared in a public repository.
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from importlib import metadata
from typing import Any

import psutil


def cpu_model() -> str:
    """Marketing name of the CPU, e.g. 'Intel(R) Core(TM) i7-1365U'."""
    name = ""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        elif sys.platform == "darwin":
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        else:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1]
                        break
    except (OSError, subprocess.SubprocessError):
        pass
    return " ".join((name or platform.processor() or "unknown CPU").split())


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def os_name() -> str:
    system, release = platform.system(), platform.release()
    if system == "Windows":
        build = platform.version().split(".")[-1]
        if build.isdigit() and int(build) >= 22000:  # Python reports Windows 11 as '10'
            release = "11"
    return f"{system} {release}"


def machine_info() -> dict[str, Any]:
    return {
        "cpu_model": cpu_model(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": os_name(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "neurolib": _version("neurolib"),
        "numba": _version("numba"),
        "numpy": _version("numpy"),
    }


def machine_label(info: dict[str, Any]) -> str:
    """Short folder-friendly label, e.g. 'intel-core-i7-1365u-10c-32gb'."""
    cpu = re.sub(r"\((r|tm)\)|cpu|processor|with radeon.*|@.*", "", info["cpu_model"].lower())
    cpu = re.sub(r"\b\d+(th|nd|rd|st) gen\b", "", cpu)
    cpu = re.sub(r"[^a-z0-9]+", "-", cpu).strip("-")
    return f"{cpu}-{info['cores_physical']}c-{round(info['ram_gb'])}gb"
