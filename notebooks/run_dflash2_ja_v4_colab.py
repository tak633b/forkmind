#!/usr/bin/env python3
"""Standalone Colab A100/H100 Large-Scale Japanese Long-Form DFlash-2 v4 KL Distillation.

Run on Colab A100 80GB:
  python3 -u run_dflash2_ja_v4_colab.py
"""
from __future__ import annotations

import gc
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

TARGET_MODEL_ID = os.environ.get("TARGET_MODEL_ID", "meta-models/Muse-Glimmer-1.5-30B")
BASE_DRAFT_ID = os.environ.get("BASE_DRAFT_ID", "meta-models/Muse-Glimmer-1.5-30B-assistant")
WORK_DIR = Path(os.environ.get("WORK_DIR", "/content/forkmind_dflash2_v4"))
CACHE_DIR = WORK_DIR / "teacher_cache"
OUT_DIR = WORK_DIR / "ja-dflash2-v4-bf16"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_JA_LONG = int(os.environ.get("NUM_JA_LONG", "2000"))
NUM_CODE = int(os.environ.get("NUM_CODE", "400"))
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "512"))
BLOCK_SIZE = 16
MASK_ID = 201818
TOPK_KL = 64
STAGE1_STEPS = int(os.environ.get("STAGE1_STEPS", "3500"))
STAGE1_LR = float(os.environ.get("STAGE1_LR", "1.5e-4"))
LORA_RANK = int(os.environ.get("LORA_RANK", "64"))
TARGET_LAYER_IDS = [1, 13, 25, 37, 49]
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0

random.seed(20270101)
torch.manual_seed(20270101)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, offset: int, theta: float = 500000.0) -> torch.Tensor:
    B, H, L, D = x.shape
    half = D // 2
    freqs = torch.pow(theta, -2.0 * torch.arange(half, device=x.device, dtype=torch.float32) / D)
    pos = torch.arange(offset, offset + L, device=x.device, dtype=torch.float32)
    angles = pos[:, None] * freqs[None, :]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x0, x1 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).to(x.dtype)


def grouped_dynamic_convolve(hidden: torch.Tensor, dynamic: torch.Tensor, base: torch.Tensor, group_size: int) -> torch.Tensor:
    B, L, H = hidden.shape
    G = H // group_size
    blocks = hidden.view(B, L, G, group_size)
    dyn = dynamic.view(B, L, base.shape[0], G, 1)
    out = torch.zeros_like(blocks)
    for off in range(base.shape[0]):
        vals = blocks if off == 0 else torch.cat([torch.zeros_like(blocks[:, :off]), blocks[:, :-off]], dim=1)
        k = base[off].view(1, 1, G, group_size).to(hidden.dtype)
        out = out + (k + dyn[:, :, off]) * vals
    return out.view(B, L, H)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int = 6656, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * groups, bias=False)

    def prepare(self, x: torch.Tensor):
        G = x.shape[-1] // self.group_size
        dyn = self.kernel_projection(x).view(*x.shape[:-1], 2, self.kernel_size, G)
        return grouped_dynamic_convolve(x, dyn[..., 0, :, :], self.base_kernel[0], self.group_size), dyn[..., 1, :, :]

    def finish(self, x: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
        return grouped_dynamic_convolve(x, dyn, self.base_kernel[1], self.group_size)


class DFlashAttention(nn.Module):
    def __init__(self, hidden_size=6656, n_heads=32, n_kv_heads=8, head_dim=128, eps=1e-5):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

    def forward(self, x: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        S = x_ctx.shape[1]
        q = self.q_norm(self.q_proj(x).view(B, L, self.n_heads, self.head_dim)).transpose(1, 2)
        kc = self.k_norm(self.k_proj(x_ctx).view(B, S, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        vc = self.v_proj(x_ctx).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        kp = self.k_norm(self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        vp = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, offset=S)
        kc = apply_rope(kc, offset=0)
        kp = apply_rope(kp, offset=S)
        k = torch.cat([kc, kp], dim=2)
        v = torch.cat([vc, vp], dim=2)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, L, -1))


class DFlashMLP(nn.Module):
    def __init__(self, hidden_size=6656, intermediate_size=19968):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, hidden_size=6656, intermediate_size=19968):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.attention_conv = GroupedDynamicCausalConv(hidden_size)
        self.mlp_conv = GroupedDynamicCausalConv(hidden_size)
        self.self_attn = DFlashAttention(hidden_size)
        self.mlp = DFlashMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        res = x
        h, dyn = self.attention_conv.prepare(self.input_layernorm(x))
        x = res + self.attention_conv.finish(self.self_attn(h, x_ctx), dyn)
        res = x
        h, dyn = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return res + self.mlp_conv.finish(self.mlp(h), dyn)


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size=202048, hidden_size=6656, rank=256, top_k=16):
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Embedding(vocab_size, rank)
        self.successor_codebook = nn.Embedding(vocab_size, rank)
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)


class DFlash2DraftModel(nn.Module):
    def __init__(self, hidden_size=6656, intermediate_size=19968, num_layers=5, vocab_size=202048):
        super().__init__()
        self.fc = nn.Linear(5 * hidden_size, hidden_size, bias=False)
        self.hidden_norm = RMSNorm(hidden_size)
        self.layers = nn.ModuleList([DFlash2DecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)])
        self.norm = RMSNorm(hidden_size)
        self.candidate_selector = CandidateSelector(vocab_size, hidden_size)

    def forward_hidden(self, inputs_embeds: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        h_ctx = self.hidden_norm(self.fc(target_hidden))
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, h_ctx)
        return self.norm(h[:, 1:])


def build_corpus() -> list[tuple[str, str, str]]:
    samples = []
    print("[DATA] Loading Japanese long-form + coding datasets...", flush=True)
    try:
        ds_ja = load_dataset("llm-jp/oasst2-ja", split="train")
        for row in ds_ja:
            msgs = row.get("messages") or []
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant" and len(msgs[-1].get("content", "")) >= 180:
                samples.append(("ja", msgs[-2]["content"], msgs[-1]["content"]))
                if len(samples) >= NUM_JA_LONG // 2:
                    break
    except Exception as e:
        print(f"  [WARN] oasst2-ja: {e}", flush=True)

    try:
        ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True)
        for row in ds_wiki:
            txt = (row.get("text") or "").strip()
            title = row.get("title", "")
            if len(txt) >= 400:
                samples.append(("ja", f"「{title}」について、日本語で分かりやすく解説してください。", txt[:1200]))
                if sum(1 for s in samples if s[0] == "ja") >= NUM_JA_LONG:
                    break
    except Exception as e:
        print(f"  [WARN] wikipedia-ja: {e}", flush=True)

    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        for row in ds_code.shuffle(seed=42).select(range(min(NUM_CODE, len(ds_code)))):
            samples.append(("code", row["instruction"], row["output"]))
    except Exception as e:
        print(f"  [WARN] python_code: {e}", flush=True)

    random.shuffle(samples)
    print(f"[DATA] Ready: {len(samples)} (JA={sum(1 for s in samples if s[0]=='ja')}, CODE={sum(1 for s in samples if s[0]=='code')})", flush=True)
    return samples


def main() -> None:
    t0 = time.perf_counter()
    print(f"[INIT] GPU={torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    shard_files = sorted(CACHE_DIR.glob("shard_*.pt"))
    if not (CACHE_DIR / "shared_heads.pt").is_file() or not shard_files:
        samples = build_corpus()
        tok = AutoTokenizer.from_pretrained(TARGET_MODEL_ID, trust_remote_code=True)

        def encode_direct(u: str, a: str | None = None) -> list[int]:
            ids = [200000, 200022, 1556, 200023]
            ids.extend(tok.encode(u, add_special_tokens=False))
            ids.extend([200008, 200022, 140680, 328, 76976, 200023])
            if a is not None:
                ids.extend(tok.encode(a, add_special_tokens=False))
                ids.append(200008)
            return ids

        print(f"[TARGET] Loading {TARGET_MODEL_ID} (4-bit BnB for fast extraction)...", flush=True)
        q_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        target = AutoModelForImageTextToText.from_pretrained(
            TARGET_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=q_cfg,
            trust_remote_code=True,
        )
        target.eval()
        embed_w = target.get_input_embeddings().weight.detach().to(torch.bfloat16).cpu()
        lm_head_w = target.get_output_embeddings().weight.detach().to(torch.bfloat16).cpu()
        torch.save({"embed_w": embed_w, "lm_head_w": lm_head_w}, CACHE_DIR / "shared_heads.pt")

        captured = {}
        if hasattr(target, "language_model") and hasattr(target.language_model, "model"):
            layers_mod = target.language_model.model.layers
        elif hasattr(target, "model") and hasattr(target.model, "language_model"):
            layers_mod = target.model.language_model.layers
        else:
            layers_mod = target.model.layers
        hooks = []
        for lid in TARGET_LAYER_IDS:
            def _mk(i):
                def _hook(_m, _inp, out):
                    captured[i] = (out[0] if isinstance(out, tuple) else out).detach()
                return _hook
            hooks.append(layers_mod[lid].register_forward_hook(_mk(lid)))

        shard_items, shard_idx = [], 0
        with torch.no_grad():
            for idx, (kind, u_txt, a_txt) in enumerate(samples):
                p_ids = encode_direct(u_txt)
                f_ids = encode_direct(u_txt, a_txt)[:MAX_SEQ_LEN]
                if len(f_ids) < len(p_ids) + BLOCK_SIZE + 4:
                    continue
                inp = torch.tensor([f_ids], device=target.device, dtype=torch.long)
                out = target(inp, use_cache=False)
                r_start = len(p_ids)
                resp_logits = out.logits[0, r_start:].float()
                top_vals, top_idx = torch.topk(resp_logits, k=TOPK_KL, dim=-1)
                h_cat = torch.cat([captured[lid][0] for lid in TARGET_LAYER_IDS], dim=-1).to(torch.bfloat16).cpu()
                shard_items.append({
                    "kind": kind,
                    "f_ids": torch.tensor(f_ids, dtype=torch.int32),
                    "r_start": r_start,
                    "h_cat": h_cat,
                    "top_vals": top_vals.to(torch.float16).cpu(),
                    "top_idx": top_idx.to(torch.int32).cpu(),
                })
                if len(shard_items) >= 100:
                    torch.save(shard_items, CACHE_DIR / f"shard_{shard_idx:04d}.pt")
                    shard_items.clear()
                    shard_idx += 1
                    print(f"  [EXTRACT] saved shard {shard_idx} ({idx+1}/{len(samples)}, {time.perf_counter()-t0:.0f}s)", flush=True)
        if shard_items:
            torch.save(shard_items, CACHE_DIR / f"shard_{shard_idx:04d}.pt")
            shard_idx += 1

        for h in hooks:
            h.remove()
        del target
        gc.collect()
        torch.cuda.empty_cache()
        shard_files = sorted(CACHE_DIR.glob("shard_*.pt"))
        print(f"[EXTRACT] Done! {len(shard_files)} shards cached in {time.perf_counter()-t0:.0f}s", flush=True)

    # Stage 1: KL + CE Distillation
    device = torch.device("cuda")
    heads = torch.load(CACHE_DIR / "shared_heads.pt", map_location="cpu")
    embed_w = heads["embed_w"].to(device)
    lm_head_w = heads["lm_head_w"].to(device)

    draft_path = Path(BASE_DRAFT_ID) if Path(BASE_DRAFT_ID).exists() else Path(snapshot_download(BASE_DRAFT_ID))
    raw_sd = load_file(str(draft_path / "model.safetensors"))
    for k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
        if k in raw_sd:
            raw_sd[f"{k}.weight"] = raw_sd.pop(k)

    draft = DFlash2DraftModel().to(device=device, dtype=torch.bfloat16)
    draft.load_state_dict(raw_sd, strict=True)
    lora_cfg = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_RANK * 2, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "fc"],
    )
    draft = get_peft_model(draft, lora_cfg)
    draft.print_trainable_parameters()

    val_data = torch.load(shard_files[0], map_location="cpu")[:32]
    train_shards = shard_files[1:] if len(shard_files) > 1 else shard_files
    pos_w = torch.exp(-torch.arange(BLOCK_SIZE - 1, device=device, dtype=torch.float32) / 7.0)
    pos_w = pos_w / pos_w.sum()

    @torch.no_grad()
    def eval_tau(label: str):
        draft.eval()
        ja_tau = ja_n = cd_tau = cd_n = 0
        for item in val_data:
            f_ids = item["f_ids"].tolist()
            r_start = item["r_start"]
            h_cat = item["h_cat"].to(device)
            span = len(f_ids) - BLOCK_SIZE - r_start
            if span <= 2:
                continue
            pos = r_start + span // 2
            blk = torch.tensor([[f_ids[pos]] + [MASK_ID] * (BLOCK_SIZE - 1)], device=device)
            emb = F.embedding(blk, embed_w)
            hid = draft.forward_hidden(emb, h_cat[:pos + 1].unsqueeze(0))
            preds = F.linear(hid, lm_head_w).argmax(-1)[0].tolist()
            tgts = f_ids[pos + 1 : pos + BLOCK_SIZE]
            acc = 0
            for a, b in zip(preds, tgts):
                if a == b:
                    acc += 1
                else:
                    break
            if item["kind"] == "ja":
                ja_tau += acc + 1
                ja_n += 1
            else:
                cd_tau += acc + 1
                cd_n += 1
        print(f"  [EVAL {label:10s}] JA_LONG tau={ja_tau/max(ja_n,1):.2f} (n={ja_n}) | CODE tau={cd_tau/max(cd_n,1):.2f} (n={cd_n})", flush=True)
        draft.train()

    eval_tau("BEFORE")
    opt = torch.optim.AdamW(draft.parameters(), lr=STAGE1_LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STAGE1_STEPS, eta_min=STAGE1_LR * 0.1)

    cur_shard = []
    step = 0
    running = 0.0
    t_tr = time.perf_counter()
    draft.train()
    while step < STAGE1_STEPS:
        if not cur_shard:
            cur_shard = torch.load(random.choice(train_shards), map_location="cpu")
            random.shuffle(cur_shard)
        item = cur_shard.pop()
        f_ids = item["f_ids"].tolist()
        r_start = item["r_start"]
        if len(f_ids) <= r_start + BLOCK_SIZE + 1:
            continue
        pos = random.randint(r_start, len(f_ids) - BLOCK_SIZE - 1)
        h_ctx = item["h_cat"][:pos + 1].unsqueeze(0).to(device)
        blk = torch.tensor([[f_ids[pos]] + [MASK_ID] * (BLOCK_SIZE - 1)], device=device)
        tgt = torch.tensor(f_ids[pos + 1 : pos + BLOCK_SIZE], device=device, dtype=torch.long)

        rel = pos - r_start
        t_vals = item["top_vals"][rel : rel + BLOCK_SIZE - 1].float().to(device)
        t_idx = item["top_idx"][rel : rel + BLOCK_SIZE - 1].long().to(device)

        emb = F.embedding(blk, embed_w)
        hid = draft.forward_hidden(emb, h_ctx)
        raw_logits = F.linear(hid, lm_head_w)[0].float()
        scaled_logits = torch.tanh((raw_logits * OUT_MULT) / SOFTCAP) * SOFTCAP

        ce = F.cross_entropy(scaled_logits, tgt, reduction="none")
        d_top = torch.gather(scaled_logits, dim=-1, index=t_idx)
        kl = F.kl_div(F.log_softmax(d_top, dim=-1), F.softmax(t_vals, dim=-1), reduction="none").sum(-1)
        loss = ((0.7 * kl + 0.3 * ce) * pos_w).sum()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        opt.step()
        sched.step()

        step += 1
        running += loss.item()
        if step % 500 == 0:
            print(f"  [TRAIN] step {step}/{STAGE1_STEPS} | loss={running/500:.4f} | {time.perf_counter()-t_tr:.0f}s", flush=True)
            running = 0.0
            eval_tau(f"STEP_{step}")

    draft = draft.merge_and_unload()
    eval_tau("FINAL_V4")

    # Export exact 81-tensor BF16 safetensors
    orig_keys = set(load_file(str(draft_path / "model.safetensors")).keys())
    export_sd = {}
    for k, v in draft.state_dict().items():
        out_k = k[:-7] if k in ("candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight") else k
        if out_k in orig_keys:
            export_sd[out_k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    assert set(export_sd.keys()) == orig_keys
    save_file(export_sd, str(OUT_DIR / "model.safetensors"))
    for fn in draft_path.iterdir():
        if fn.is_file() and not fn.name.endswith(".safetensors"):
            shutil.copy2(fn, OUT_DIR / fn.name)
    print(f"[DONE] Exported {len(export_sd)} tensors -> {OUT_DIR} in {time.perf_counter()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
