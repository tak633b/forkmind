#!/usr/bin/env python3
"""ForkMind v1.6 Local Embeddings Engine (`POST /v1/embeddings`).

Lazy-loads a local HuggingFace/PyTorch embedding model (auto-detecting cached
`cl-nagoya/ruri-v3-130m`, `ruri-v3-30m`, or `BAAI/bge-m3` on Apple Silicon MPS)
with L2 normalization and optional Matryoshka `dimensions` truncation.
"""
from __future__ import annotations

import glob
import os
import threading
import time
from pathlib import Path
from typing import Optional


def find_default_embed_model() -> Optional[str]:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for name in (
        "models--cl-nagoya--ruri-v3-130m",
        "models--cl-nagoya--ruri-v3-30m",
        "models--BAAI--bge-m3",
    ):
        snaps = sorted(glob.glob(str(hub / name / "snapshots" / "*")))
        if snaps and os.path.isdir(snaps[-1]):
            return snaps[-1]
    return None


class ForkMindEmbedder:
    """Thread-safe lazy-loading local embeddings engine (MPS / CPU)."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or find_default_embed_model()
        self.model_name = self._pretty_name(self.model_path) if self.model_path else "none"
        self._lock = threading.Lock()
        self._tok = None
        self._mod = None
        self._device = "cpu"
        self.dim = 0
        self.load_sec = 0.0
        self.stats = {
            "embed_requests": 0,
            "embed_texts": 0,
            "embed_tokens": 0,
        }

    @staticmethod
    def _pretty_name(path: str) -> str:
        p = str(path)
        if "ruri-v3-130m" in p:
            return "cl-nagoya/ruri-v3-130m"
        if "ruri-v3-30m" in p:
            return "cl-nagoya/ruri-v3-30m"
        if "bge-m3" in p:
            return "BAAI/bge-m3"
        return os.path.basename(p.rstrip("/")) or "forkmind-embed"

    @property
    def available(self) -> bool:
        return bool(self.model_path)

    @property
    def loaded(self) -> bool:
        return self._mod is not None

    def _ensure_loaded(self) -> None:
        if self._mod is not None:
            return
        if not self.model_path:
            raise RuntimeError("No embedding model configured (--embed-model).")
        import torch
        from transformers import AutoModel, AutoTokenizer

        t0 = time.perf_counter()
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(self.model_path)
        self._mod = AutoModel.from_pretrained(self.model_path).to(self._device).eval()
        self.dim = int(getattr(self._mod.config, "hidden_size", 0) or 0)
        self.load_sec = round(time.perf_counter() - t0, 3)

    def embed(
        self,
        texts: list[str],
        dimensions: Optional[int] = None,
    ) -> tuple[list[list[float]], int]:
        """Compute L2-normalized embeddings for `texts`. Returns (vectors, total_tokens)."""
        if not texts:
            return [], 0
        import torch

        with self._lock:
            self._ensure_loaded()
            inp = self._tok(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            total_toks = int(inp["attention_mask"].sum().item())
            inp_dev = {k: v.to(self._device) for k, v in inp.items()}
            with torch.no_grad():
                out = self._mod(**inp_dev).last_hidden_state
                mask = inp_dev["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                if dimensions is not None and 0 < int(dimensions) < pooled.shape[-1]:
                    pooled = pooled[:, : int(dimensions)]
                normed = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs = normed.cpu().float().tolist()
            self.stats["embed_requests"] += 1
            self.stats["embed_texts"] += len(texts)
            self.stats["embed_tokens"] += total_toks
            return vecs, total_toks
