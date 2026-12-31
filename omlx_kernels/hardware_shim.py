# SPDX-License-Identifier: Apache-2.0
"""Minimal Apple Silicon hardware detection and optional kernel stubs for standalone ForkMind."""
from __future__ import annotations

import functools
import re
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


def is_nax_available() -> bool:
    """NAX kernels are only available when explicitly bundled; default False in standalone mode."""
    return False


class _DisabledKernelStub:
    """Graceful no-op stub for optional oMLX C++/NAX kernels not bundled in ForkMind."""

    MIN_ROWS = 999999
    MAX_ROWS = -1
    MIN_N = 999999
    GROUP_SIZE = 64

    def eligible(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def is_available(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        def _noop(*args: Any, **kwargs: Any):
            return None
        return _noop


class _MatrixRowsQMMFallback(_DisabledKernelStub):
    """Fallback to native mx.quantized_matmul for DraftVocabulary row-sliced scoring."""

    def quantized_matmul(
        self,
        x: Any,
        w: Any,
        scales: Any,
        biases: Any = None,
        *,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
        transpose: bool = True,
    ) -> Any:
        import mlx.core as mx

        return mx.quantized_matmul(
            x,
            w,
            scales,
            biases,
            transpose=transpose,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )


matrix_rows_qmm = _MatrixRowsQMMFallback()
nax_skinny_qmm = _DisabledKernelStub()
row_table_qmm = _DisabledKernelStub()
