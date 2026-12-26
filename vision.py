#!/usr/bin/env python3
"""ForkMind v1.6 Multimodal Vision Engine (`image_url` / base64 support via `mlx_vlm`).

Detects image blocks in OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`)
requests, lazy-loads the `mlx_vlm` vision tower for `--model-dir` (0 GB overhead for text-only traffic),
and generates grounded visual responses safely on the GPU thread.
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from profiles import ModelProfile, clean_model_output


def message_has_images(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


def _save_image_ref(ref: str, tmp_files: list[str]) -> Optional[str]:
    if not ref:
        return None
    if ref.startswith("data:image/"):
        header, _, b64 = ref.partition(",")
        ext = ".png"
        if "jpeg" in header or "jpg" in header:
            ext = ".jpg"
        elif "webp" in header:
            ext = ".webp"
        raw = base64.b64decode(b64)
        fd, path = tempfile.mkstemp(prefix="forkmind_img_", suffix=ext)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        tmp_files.append(path)
        return path
    if ref.startswith(("http://", "https://")):
        req = urllib.request.Request(ref, headers={"User-Agent": "ForkMind/1.6"})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
        fd, path = tempfile.mkstemp(prefix="forkmind_img_", suffix=".png")
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        tmp_files.append(path)
        return path
    if os.path.isfile(ref):
        return ref
    return None


def extract_vision_prompt_and_images(messages: list[dict]) -> tuple[str, list[str], list[str]]:
    """Extract (text_prompt, image_paths, temp_files_to_cleanup) from OpenAI/Anthropic messages."""
    text_parts: list[str] = []
    img_paths: list[str] = []
    tmp_files: list[str] = []

    for m in messages:
        role = m.get("role", "user")
        c = m.get("content")
        if isinstance(c, str):
            if c.strip():
                text_parts.append(f"{role}: {c.strip()}" if role == "system" else c.strip())
        elif isinstance(c, list):
            local_txt = []
            for blk in c:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type", "")
                if btype in ("text", "input_text"):
                    t = str(blk.get("text", "")).strip()
                    if t:
                        local_txt.append(t)
                elif btype == "image_url":
                    iu = blk.get("image_url")
                    url = iu.get("url", "") if isinstance(iu, dict) else str(iu or "")
                    p = _save_image_ref(url, tmp_files)
                    if p:
                        img_paths.append(p)
                elif btype == "input_image":
                    url = str(blk.get("image_url") or blk.get("url") or "")
                    p = _save_image_ref(url, tmp_files)
                    if p:
                        img_paths.append(p)
                elif btype == "image":
                    src = blk.get("source") or {}
                    if src.get("type") == "base64" and src.get("data"):
                        mt = src.get("media_type", "image/png")
                        p = _save_image_ref(f"data:{mt};base64,{src['data']}", tmp_files)
                        if p:
                            img_paths.append(p)
            if local_txt:
                joined = "\n".join(local_txt)
                text_parts.append(f"{role}: {joined}" if role == "system" else joined)

    return "\n\n".join(text_parts) or "Describe this image.", img_paths, tmp_files


class ForkMindVision:
    """Lazy-loading `mlx_vlm` multimodal vision handler for models with a vision tower."""

    def __init__(self, model_dir: str, profile: ModelProfile):
        self.model_dir = model_dir
        self.profile = profile
        self._vlm = None
        self._proc = None
        self._cfg = None
        self.supported = self._check_vision_capable(model_dir)
        self.load_sec = 0.0
        self.stats = {
            "vision_requests": 0,
            "vision_images": 0,
        }

    @staticmethod
    def _check_vision_capable(model_dir: str) -> bool:
        cfg_p = Path(model_dir) / "config.json"
        if not cfg_p.is_file():
            return False
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            return any(k in cfg for k in ("vision_config", "visual_config", "image_token_id"))
        except Exception:
            return False

    @property
    def loaded(self) -> bool:
        return self._vlm is not None

    def _ensure_loaded(self) -> None:
        if self._vlm is not None:
            return
        import mlx_vlm
        from mlx_vlm.utils import load_config

        t0 = time.perf_counter()
        self._vlm, self._proc = mlx_vlm.load(self.model_dir)
        self._cfg = load_config(self.model_dir)
        self.load_sec = round(time.perf_counter() - t0, 3)

    def generate(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.0,
        enable_think: bool = False,
    ) -> tuple[str, str, int, float]:
        """Run multimodal vision generation. Returns (answer, reasoning, comp_tokens, elapsed_sec)."""
        if not self.supported:
            raise RuntimeError(f"Model {self.model_dir} does not include a vision tower.")
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        t0 = time.perf_counter()
        text_prompt, img_paths, tmp_files = extract_vision_prompt_and_images(messages)
        try:
            self._ensure_loaded()
            prompt = apply_chat_template(self._proc, self._cfg, text_prompt, num_images=len(img_paths))
            if self.profile.uses_glimmer_channels and prompt.endswith("<|start|>assistant"):
                prompt += " to=self<|message|>" if enable_think else " to=user<|message|>"
            res = mlx_vlm.generate(
                self._vlm,
                self._proc,
                prompt,
                image=img_paths,
                max_tokens=max_tokens,
                temperature=temperature,
                verbose=False,
            )
            raw = getattr(res, "text", str(res))
            ans, reas = clean_model_output(raw, self.profile, keep_thinking=enable_think)
            comp_toks = int(getattr(res, "generation_tokens", len(ans.split())) or 0)
            self.stats["vision_requests"] += 1
            self.stats["vision_images"] += len(img_paths)
            return ans, reas, comp_toks, round(time.perf_counter() - t0, 3)
        finally:
            for p in tmp_files:
                try:
                    os.unlink(p)
                except OSError:
                    pass
