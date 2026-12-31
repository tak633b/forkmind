# SPDX-License-Identifier: Apache-2.0
"""Standalone Apple Silicon DFlash-2 verify Metal kernels & draft vocabulary pruning.

Adapted from jundot/omlx (Apache-2.0), youssofal/mtplx (Apache-2.0),
and ARahim3/mlx-dspark (MIT). See NOTICE for full attributions.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from omlx_kernels.qwen35_verify_qmm import (
    apply_verify_qmm_patch,
    choose_routes,
    set_verify_qmm_armed,
)
from omlx_kernels.vocabulary import DraftVocabulary

_PATCHED = False


def apply_verify_kernels(target_model=None, draft_model=None) -> bool:
    """Patch nn.QuantizedLinear once and optionally calibrate per-layer routes on this GPU."""
    global _PATCHED
    if not _PATCHED:
        _PATCHED = bool(apply_verify_qmm_patch())
    if _PATCHED and target_model is not None:
        try:
            choose_routes(target_model, draft_model)
        except Exception:
            pass
    return _PATCHED


@contextmanager
def verify_qmm_armed(enabled: bool = True) -> Iterator[None]:
    """Arm custom verify QMM/MMA Metal kernels for the duration of a DFlash-2 target verify call."""
    if not enabled:
        yield
        return
    set_verify_qmm_armed(True)
    try:
        yield
    finally:
        set_verify_qmm_armed(False)


__all__ = ["DraftVocabulary", "apply_verify_kernels", "verify_qmm_armed"]
