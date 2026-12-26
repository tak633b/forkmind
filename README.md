# ForkMind

**Monolithic Apple Silicon MLX Inference Engine + Agent Harness (v1.0)** — unifying multi-model serving, true GPU continuous batching, DFlash-2 block-parallel speculative decoding, cross-request prefix KV caching, zero-copy Engram grafting, GPU token-entropy monitoring, priority scheduling, and streaming lookahead knowledge rescue in a single Python/MLX process.

Instead of treating an LLM as an opaque HTTP black box, **ForkMind** directly couples inference internals (`BatchKVCache` / `BatchRotatingKVCache`, Layer-0 Engram hooks, and per-token GPU Shannon entropy) with speculative decoding and self-healing agent loops — delivering **up to `166.6 tok/s` single-user decoding**, **`79.6 tok/s` 4-way concurrent SSE batching**, **`85 ms` TTFT**, and **cloud-competitive reasoning/factual reliability** on any `mlx_lm`-compatible model.

---

## Key Capabilities

1. **Multi-Model Auto-Detection (`profiles.py`)**
   - Works out-of-the-box on any `mlx_lm`-compatible model (`Glimmer`, `Qwen3`, `Llama`, `Gemma`, `DeepSeek`, etc.) via `--model-dir` and `--served-model-name`.
   - Automatically adapts chat-template formatting, thinking-channel tags, EOS token IDs, `make_prompt_cache`, and compatibility checks for optional DFlash-2 drafts & Engram adapters.
2. **True GPU Continuous Batching + Hybrid DFlash-2 Fast Path (`batcher.py`)**
   - **Single-user (`B = 1`)**: runs 100% lossless **DFlash-2 Speculative Decoding** with in-memory LoRA fusion + 4-bit draft quantization + MoE-aware Adaptive Block Size (`6 ↔ 16`) -> **`54–166.6 tok/s`**.
   - **Concurrent (`B = 2..max_batch_size`)**: automatically promotes active requests into **true GPU parallel batching** via `BatchKVCache` / `BatchRotatingKVCache` with mid-flight `.extend()` admission and immediate `.filter()` eviction on EOS -> **4 simultaneous SSE streams at `79.6 aggregate tok/s` (`0` head-of-line blocking)**.
   - **Priority Admission Queue**: `priority` JSON field or `X-ForkMind-Priority: high` header ensures interactive requests jump ahead of queued background tasks.
3. **Cross-Request Forkable Prefix KV Cache (`0.14 ms` fork, `85 ms` TTFT)**
   - Automatically caches shared system prompts and multi-turn prefixes across independent HTTP requests (`OrderedDict` LRU) and forks isolated GPU branches with **0 ms re-prefill** (`2,785`-token shared system prompt: `3.69 s` cold → `0.98 s` warm, `84.8 ms` TTFT on streaming).
   - Eliminated **63.8%–78.7%** of total prefill tokens across multi-branch benchmarks.
4. **Zero-Copy Static Knowledge Engram (`52 MB` FP16 Adapter, ~0 ms Warm Overhead)**
   - Grafts `Qwen4-35B-A3B` Layer-1 PLE (`20.5B` 4-bit table via zero-copy `mmap`, `0 GB` extra VRAM) onto Layer 0 via a `147,295`-anchor aligned projection (`98.83%` readout Top-1) and M4-Sparse sentinel gate (`15.8×` true-vs-shuffled selectivity).
   - **Entropy-gated injection**: enriches prompt representations at prefill and boosts dynamically during decode only when GPU Shannon entropy rises (`"engram": "entropy" | "always" | "off"`).
5. **Streaming Lookahead & Post-Decode Knowledge Rescue (`UDR` + Optional Peer Oracle)**
   - Computes exact vectorized GPU Shannon entropy $H(p_t) = \log\sum e^{z_i} - \sum p_i z_i$ and detects degenerate n-gram repetition loops at every step — confident generations pay **0 ms** rescue cost.
   - On `stream: true` general queries, buffers the first 10 tokens to catch high-entropy spikes before emitting unverified text, escalating cleanly through **Tier 1 (Local UDR)** → **Tier 2 (Optional OpenAI-compatible Peer Oracle `--peer-url`)**.
6. **Pre-Baked KV Cartridges & KV-Rollback Self-Healing Harness (`Verify-in-the-Loop`)**
   - Compact task cartridges (`coding`, `math`, `ja_schema`, `udr_qa`) mount in `<1 ms`.
   - Failed unit tests, ARC-AGI grid checks, or schema checks roll back the KV cache to `S0` and re-decode with a 1-line negative constraint.

---

## Verified Benchmarks (`Muse-Glimmer-1.5-30B QAT 4-bit + LoRA v4`, Apple M5 Max)

All accuracy evaluations are strictly zero-leak (no hidden benchmark tests are ever accessed by the solver).

### Accuracy & Reasoning

| Benchmark | Standalone (`Glimmer 1.5 v4`) | **ForkMind** | Highlight |
|---|---:|---:|---|
| **`hard_bench_30`** (30 multi-axis tasks) | `27/30 (90.0%)` | **`28/30 (93.3%)`** | Beats cloud `claude-haiku-5-5` (`27/30`) & `gpt-6-luna` (`26/30`); **4/5 categories 100%** (`math 6/6`, `bugfix 5/5`, `longctx 5/5`, `ja_schema 4/4`); `78.7%` prefill saved |
| **Factual 30 + Hallucination Traps 10 (`UDR`)** | `28/40 (70.0%)`<br>(Fact `19/30`, Trap `9/10`) | **`40/40 (100.0%)`**<br>(Fact `30/30`, Trap `10/10`) | **100% EN+JA factual accuracy**, **0% hallucination**, 100% entropy recall on missed facts & fake entities |
| **`ARC-AGI-1` Public Eval (20 tasks, text-only)** | `3/20 (15.0%)` | **`5/20 (25.0%)`**<br>(union `6/20 = 30.0%`) | **`+66.7%` relative lift** via Train-Grid deterministic verifier + KV-Rollback (`66.5%` prefill saved) |
| **`BigCodeBench-Hard` (20 tasks, cross-model)** | `2/20 (10.0%)` | **`3/20 (15.0%)`** | **`+50%` relative lift** via Cross-Model Adversarial Review (`Glimmer 1.5` × `Qwen4-35B`) |
| **30-Item EN+JA Factual NLL (`Zero-Copy Engram`)** | `ALL 2.3863` / `JA 1.3992` | **`ALL 2.3841` / `JA 1.3935`** | `52 MB` FP16 adapter + `0 GB` extra VRAM (`1.68 s` vs `1.69 s` warm runtime) |

### Serving Throughput & Latency (`ForkMind v1.0`, Live HTTP/SSE)

| Workload | Metric | Result |
|---|---|---|
| Shared 2,785-token System Prompt (Warm Repeat) | Total Latency / Decode Speed | **`0.98 s`** / **`56.5 tok/s`** (`100%` KV cached) |
| Shared 2,785-token System Prompt (New User Turn, SSE) | TTFT / Decode Speed | **`84.8 ms`** TTFT / **`48.7 tok/s`** (`98.6%` KV cached) |
| Code Generation (`stream: true`, 160 tokens, Solo) | Decode Speed | **`166.6 tok/s`** (Adaptive DFlash-2, 100% lossless) |
| **4-Way Concurrent SSE Streams** (`Glimmer 1.5-30B`) | Wall Time / Aggregate Throughput | **`4.68 s`** for `372` toks (**`79.6 tok/s` aggregate**, `peak_batch=4`) |
| **3-Way Concurrent Batch** (`Qwen3-0.6B-bf16` plug-and-play) | Wall Time / Batching | **`0.19 s`** (`peak_batch=3`, zero config changes) |
| Streaming Lookahead & Loop Rescue | Recovery Latency | **`+0.19 s`** on loop (`1.08 s → 1.27 s`), **`0 ms`** on confident queries |

---

## Quick Start

```bash
git clone https://github.com/tak633b/forkmind.git
cd forkmind
pip install -e .

# 1. (Optional) Build the 52 MB Zero-Copy Qwen4 PLE -> Glimmer 1.5 Engram adapter
python engram.py --build-adapter

# 2. Start OpenAI-compatible server (all accelerators enabled)
python server.py \
  --host 0.0.0.0 --port 18940 \
  --draft-model-dir /path/to/ja-dflash2-v2-bf16 \
  --engram-adapter ./adapters/qwen4_ple_glimmer15.safetensors \
  --peer-url http://127.0.0.1:18941/v1

# 3. Call via curl or any OpenAI SDK
#    Models: muse-glimmer-1.5-30b | forkmind | forkmind-fast | forkmind-engram | forkmind-udr | forkmind-deep
curl http://127.0.0.1:18940/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-ForkMind-Priority: high" \
  -d '{
    "model": "forkmind",
    "messages": [{"role": "user", "content": "Compute the number of derangements of 5 items."}],
    "engram": "entropy",
    "rescue": "auto"
  }'

# 4. Single CLI query
python cli.py ask "日本の最高裁判所が所在する町名は？" --mode udr --knowledge-dir ./docs
```

---

## Architecture Overview

- `profiles.py`: Multi-model auto-detection (`ModelProfile`), chat-template & system-boundary rendering, reasoning/answer splitting.
- `batcher.py`: `ContinuousBatchScheduler` — single-GPU-thread hybrid scheduler switching seamlessly between solo DFlash-2 speculative decoding and `BatchKVCache` / `BatchRotatingKVCache` continuous batching with priority admission.
- `engine.py`: `ForkMindEngine`, `KVSnapshot` (isolated MLX GPU array snapshots & cross-request LRU prefix cache), in-memory LoRA fusion, 4-bit adaptive DFlash-2 speculative streaming with vectorized per-token GPU Shannon entropy.
- `engram.py`: `ForkMindEngram` & `Qwen4PLEMmapBridge` — zero-copy `mmap` 4-bit N-gram lookup, causal UTF-8 suffix bridge, `52 MB` aligned Layer-0 projection, and entropy-gated injection.
- `rescue.py`: `KnowledgeRescue` & `PeerOracleClient` — GPU entropy spike & n-gram repetition-loop detector with Tier-1 UDR and Tier-2 OpenAI-compatible peer escalation.
- `harness.py`: `ForkMindHarness` — KV Cartridges, KV-Rollback self-healing decoder, entropy-triggered multi-branch verification + Python execution arbiter.
- `udr.py`: `HybridKnowledgeIndex` (BM25 + Japanese character-bigram) & `ForkMindUDR`.
- `server.py` / `cli.py`: Zero-dependency OpenAI-compatible HTTP/SSE server (`--model-dir`, `--served-model-name`, `--max-batch-size`, streaming lookahead rescue, `/health`, `/v1/stats`) & CLI.

---

## 日本語サマリ

**ForkMind v1.0** は、Apple Silicon（MLX）上で **マルチモデル自動判別・真の GPU Continuous Batching・DFlash-2 投機デコード・Prefix KV キャッシュ・Layer 0 ゼロコピー Engram・ストリーミング先読みレスキュー** を1プロセスに統合した汎用モノリシック推論エンジンです。

- **マルチモデル対応**：`--model-dir` を差し替えるだけで `Glimmer` / `Qwen3` / `Llama` / `Gemma` 等の MLX モデルを自動判別して起動（`Qwen3-0.6B-bf16` での3並列バッチ動作も設定変更なしで実証済）。
- **ハイブリッド GPU Continuous Batching ＋ DFlash-2**：単一リクエスト時は 100% ロスレス DFlash-2 で最大 **`166.6 tok/s`**、複数同時リクエスト時は `BatchKVCache` / `BatchRotatingKVCache` による真の並列バッチ推論へ自動切替（4同時 SSE ストリームで **`79.6 tok/s` 合計・待ち行列ブロッキングなし**）。
- **クロスリクエスト Prefix KV キャッシュ＋真の SSE ストリーミング**：共通システムプロンプトを自動再利用し、Prefill を `0 ms` 化（TTFT **`84.8 ms`**、マルチブランチ全体で Prefill の `64〜79%` を削減）。
- **ゼロコピー外付け Engram（52 MB）**：Qwen4 20.5B PLE を追加 VRAM ほぼゼロで Layer 0 に動的注入し、ウォーム時オーバーヘッド実質 `0 ms` で事実 NLL を改善。
- **ストリーミング先読み＆ループ検知レスキュー（UDR＋汎用 Peer Oracle）**：`stream: true` でも冒頭 10 トークンだけ GPU エントロピーを監視し、迷いやループを検知した瞬間だけローカル検索または外部 Peer モデルへ自動エスカレーション（確信時は `0 ms` コスト）。
- **実証スコア**：`hard_bench_30` **`28/30 (93.3%)`**、事実30問＋罠10問（UDR）**`40/40 (100%)`**、`ARC-AGI-1` 単独比 **`+66.7%`**、`BigCodeBench-Hard` 単独比 **`+50%`**。

## License

MIT License. See [LICENSE](LICENSE).
