# SPDX-License-Identifier: Apache-2.0
"""Minimal Apple Silicon hardware detection for standalone ForkMind."""
from __future__ import annotations

import functools
import importlib
import re
import subprocess
from typing import Any


@functools.lru_cache(maxsize=1)
def get_apple_gpu_generation() -> int:
    """Return Apple GPU family generation (13=M1, 14=M2, 15=M3, 16=M4, 17=M5, 0=unknown)."""
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", ""))
        m = re.search(r"g(\d+)", arch.lower())
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


@functools.lru_cache(maxsize=1)
def get_gpu_core_count() -> int:
    """Return Apple GPU core count from MLX device_info or ioreg, with generation fallback."""
    device_name = ""
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        cores = info.get("gpu_cores")
        if cores:
            return int(cores)
        device_name = str(info.get("device_name", "")).lower()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ioreg", "-rc", "AGXAccelerator"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    if "max" in device_name:
        return 32
    if get_apple_gpu_generation() >= 16:
        return 10
    return 0


def is_nax_available() -> bool:
    """Return True on Apple M5 (G17) and newer GPUs with NAX tensor units."""
    return get_apple_gpu_generation() >= 17


def __getattr__(name: str) -> Any:
    if name in ("matrix_rows_qmm", "nax_skinny_qmm", "row_table_qmm"):
        return importlib.import_module(f"omlx_kernels.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
