"""Hardware and toolchain detection.

Run as ``python -m src.hardware`` to print the report, or import
:func:`detect_device` to pick the torch device that the training CLIs use.

Why this exists as its own module: every result file in this project records
the device it was produced on.  Floating-point reductions are not bit-identical
between CPU, CUDA and Apple MPS, so "same seed, same config" only reproduces
bit-for-bit on the same backend.  Recording the backend makes that honest.
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import os
import platform
import sys

REQUIRED = ["numpy", "numba", "torch", "sklearn", "matplotlib", "yaml", "pytest", "tqdm"]


def detect_device(preference: str = "auto") -> str:
    """Return the torch device string to use.

    ``preference`` is normally ``"auto"`` (from ``compute.device`` in
    config.yaml), which resolves to CUDA if present, else Apple MPS, else CPU.
    An explicit ``"cpu"``/``"cuda"``/``"mps"`` is returned unchanged so that a
    run can be pinned to one backend for reproducibility.

    Time complexity: O(1).  Space complexity: O(1).
    """
    if preference != "auto":
        return preference
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    # MPS needs both a built binary and a working Metal device; is_available()
    # checks the latter, is_built() the former.
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def package_report() -> dict[str, str]:
    """Map each required package to its version string, or ``"MISSING"``.

    Time complexity: O(P) module imports for P packages.  Space: O(P).
    """
    report: dict[str, str] = {}
    for name in REQUIRED:
        if importlib.util.find_spec(name) is None:
            report[name] = "MISSING"
            continue
        try:
            module = __import__(name)
            report[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # a package that imports but fails is not usable
            report[name] = f"BROKEN ({exc.__class__.__name__})"
    return report


def host_report() -> dict[str, object]:
    """Collect CPU, memory, OS and Python facts for the run metadata block.

    Time complexity: O(1).  Space complexity: O(1).
    """
    info: dict[str, object] = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_usable": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "mp_start_method": multiprocessing.get_start_method(allow_none=True) or "default",
    }
    if platform.system() == "Darwin":
        # platform.processor() is useless on Apple silicon ("arm"); sysctl is not.
        try:
            import subprocess

            info["processor"] = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            mem = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
            ).stdout.strip()
            info["memory_gb"] = round(int(mem) / 1024**3, 1)
        except Exception:
            pass
    return info


def torch_report() -> dict[str, object]:
    """Describe the torch build and the accelerators it can actually reach.

    Time complexity: O(1).  Space complexity: O(1).
    """
    try:
        import torch
    except ImportError:
        return {"torch": "MISSING"}
    info: dict[str, object] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "torch_threads": torch.get_num_threads(),
        "selected_device": detect_device("auto"),
    }
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


def main() -> int:
    """Print the hardware/toolchain report.  Returns 1 if a package is missing."""
    host = host_report()
    pkgs = package_report()
    tch = torch_report()

    print("=" * 66)
    print("HOST")
    print("=" * 66)
    for key, value in host.items():
        print(f"  {key:22s} {value}")

    print("=" * 66)
    print("PACKAGES")
    print("=" * 66)
    for key, value in pkgs.items():
        print(f"  {key:22s} {value}")

    print("=" * 66)
    print("TORCH / ACCELERATOR")
    print("=" * 66)
    for key, value in tch.items():
        print(f"  {key:22s} {value}")
    print("=" * 66)

    missing = [k for k, v in pkgs.items() if v == "MISSING" or v.startswith("BROKEN")]
    if missing:
        print(f"UNUSABLE PACKAGES: {', '.join(missing)}")
        return 1
    print(f"Selected compute device: {tch.get('selected_device')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
