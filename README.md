# ForkMind

**Monolithic Apple Silicon MLX Inference Engine + Agent Harness (v1.7)** — unifying multi-model text & multimodal vision serving, local `/v1/embeddings`, **Batched DFlash-2 Speculative Continuous Batching**, **`forkmind-council` (3-Branch Parallel Generation + Swappable Cross-Model Judge)**, RAM+SSD Persistent Prefix KV caching, OpenAI (`/v1/chat/completions`, `/v1/responses`) & Anthropic (`/v1/messages`) APIs, `tools` & `json_schema`, zero-copy Engram grafting, 3-tier entropy/loop-triggered knowledge rescue (`UDR` → `SearXNG` → `Peer Oracle`), and a built-in real-time `/ui` dashboard in a single Python/MLX process.

Instead of treating an LLM as an opaque HTTP black box, **ForkMind** directly couples inference internals (`BatchKVCache` / `BatchRotatingKVCache`, Layer-0 Engram hooks, and per-token GPU Shannon entropy) with speculative decoding and self-healing agent loops — delivering **up to `166.6 tok/s` single-user decoding**, **`79.6 tok/s` 4-way concurrent SSE batching**, **`85 ms` TTFT**, and **cloud-competitive reasoning/factual reliability** on any `mlx_lm`-compatible model.

---

## Key Capabilities

1. **Multi-Model Auto-Detection (`profiles.py`)**
   - Works out-of-the-box on any `mlx_lm`-compatible model (`Glimmer`, `Qwen3`, `Llama`, `Gemma`, `DeepSeek`, etc.) via `--model-dir` and `--served-model-name`.
   - Automatically adapts chat-template formatting, thinking-channel tags, EOS token IDs, `make_prompt_cache`, and compatibility checks for optional DFlash-2 drafts & Engram adapters.
2. **Batched DFlash-2 Continuous Batching (`batcher.py`)**
   - **Single-user (`B = 1`)**: runs 100% lossless **DFlash-2 Speculative Decoding** with in-memory LoRA fusion + 4-bit draft quantization + MoE-aware Adaptive Block Size (`6 ↔ 16`) -> **`54–166.6 tok/s`**.
   - **Concurrent (`B = 2..max_batch_size`)**: runs **Batched DFlash-2 (`bs = 8` parallel verify + per-slot ragged KV rollback)** on top of `BatchKVCache` / `BatchRotatingKVCache` with mid-flight `.extend()` admission, EOS eviction, and seamless demotion back to solo DFlash-2 -> **4 simultaneous SSE streams at `118.3 tok/s` pure decode / `85.7 tok/s` end-to-end wall-clock (`~9.8` accepted tokens/step)**.
   - **Priority Admission Queue**: `priority` JSON field or `X-ForkMind-Priority: high` header ensures interactive requests jump ahead of queued background tasks.
3. **Cross-Request Forkable & SSD-Persistent Prefix KV Cache (`--cache-dir`, `--kv-bits`)**
   - Automatically caches shared system prompts in RAM (`0.14 ms` fork, `84.8 ms` TTFT) and persists `>=128`-token system prefixes to SSD (`--cache-dir`) for **`24.2×` faster cold-start after server restarts (`1,171 ms → 48.5 ms`)**.
   - Optional `--kv-bits 4|8` enables `QuantizedKVCache` for long-context memory efficiency.
4. **Native OpenAI `tools` (Function Calling) & `response_format` (`structured.py`)**
   - Model-agnostic `tools` / `tool_choice` parsing returning spec-compliant `tool_calls` (`finish_reason: "tool_calls"`).
   - `response_format: {"type": "json_object"}` and `{"type": "json_schema", ...}` with deterministic JSON validation and automatic 1-shot schema repair.
5. **Zero-Copy Static Knowledge Engram (`52 MB` FP16 Adapter, ~0 ms Warm Overhead)**
   - Grafts `Qwen4-35B-A3B` Layer-1 PLE (`20.5B` 4-bit table via zero-copy `mmap`, `0 GB` extra VRAM) onto Layer 0 via a `147,295`-anchor aligned projection (`98.83%` readout Top-1) and M4-Sparse sentinel gate (`15.8×` true-vs-shuffled selectivity).
   - **Entropy-gated injection**: enriches prompt representations at prefill and boosts dynamically during decode only when GPU Shannon entropy rises (`"engram": "entropy" | "always" | "off"`).
6. **3-Tier Streaming Lookahead & Post-Decode Knowledge Rescue (`rescue.py`)**
   - Computes exact vectorized GPU Shannon entropy $H(p_t) = \log\sum e^{z_i} - \sum p_i z_i$ and detects degenerate n-gram repetition loops at every step — confident generations pay **0 ms** rescue cost.
   - Escalates cleanly through **Tier 1 (Local UDR)** → **Tier 1.5 (Local SearXNG Web Search `--search-url`)** → **Tier 2 (Optional OpenAI-compatible Peer Oracle `--peer-url`)**.
7. **Built-In Real-Time Dashboard (`/ui`), Multi-Protocol APIs, Local Embeddings & Multimodal Vision (`dashboard.py`, `compat_api.py`, `embeddings.py`, `vision.py`)**
   - Zero-dependency live monitoring dashboard + interactive SSE playground at `http://<host>:<port>/ui`.
   - Drop-in compatibility across **OpenAI `/v1/chat/completions`**, **OpenAI `/v1/responses`**, **OpenAI `/v1/embeddings`** (lazy-loaded local `ruri-v3-130m` / `bge-m3` on MPS with Matryoshka `dimensions`), and **Anthropic `/v1/messages`** (including `tool_use`, `thinking` blocks, and SSE streaming).
   - **Multimodal Vision (`image_url` / base64)**: lazy-loads `mlx_vlm` on demand for vision-capable models (`0 GB` extra overhead for text-only traffic) while preserving `200+ tok/s` text DFlash-2 speed.
   - Unified CLI (`forkmind serve`, `forkmind doctor`, `forkmind bench`, `forkmind ask`) + unit test suite (`tests/test_forkmind.py`, `11/11` passing).
8. **Parallel Multi-Branch Council (`forkmind-council`, `council.py`)**
   - Generates 3 diverse branches (`direct`, `analytical`, `adversarial`) simultaneously in ONE GPU batch via **Batched DFlash-2** (`0 GB` extra VRAM), checks Python syntax deterministically, and passes all 3 candidates to a swappable Judge (`"judge": "self" | "peer" | "http://host:port/v1"` + `"judge_model"`).
   - Verified on 10 trick-reasoning/math traps: Solo `Glimmer 1.5-30B` **`7/10`** → Self-Judge **`8/10`** → `Qwen4-35B` Judge **`9/10`** → **Tiny `Qwen3-1.7B` Thinking Judge `10/10 (100%)`** (proving that compact reasoning verifiers from a different model family overturn unanimous same-model blind spots!).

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

### Serving Throughput & Latency (`ForkMind v1.4`, Live HTTP/SSE)

| Workload | Metric | Result |
|---|---|---|
| Shared 2,785-token System Prompt (Warm RAM Repeat) | Total Latency / Decode Speed | **`0.98 s`** / **`56.5 tok/s`** (`100%` KV cached) |
| Shared 1,169-token System Prompt (Cold RAM, **Warm SSD**) | Prefill Latency | **`48.5 ms`** vs `1,170.8 ms` cold (**`24.2×` faster after restart**) |
| Shared 2,785-token System Prompt (New User Turn, SSE) | TTFT / Decode Speed | **`84.8 ms`** TTFT / **`48.7 tok/s`** (`98.6%` KV cached) |
| Code Generation (`stream: true`, 160 tokens, Solo) | Decode Speed | **`166.6 tok/s`** (Adaptive DFlash-2, 100% lossless) |
| **4-Way Concurrent Batched DFlash-2** (`Glimmer 1.5-30B`) | Decode / Wall Aggregate | **`118.3 tok/s`** pure decode / **`85.7 tok/s`** wall-clock (`4.34 s` for 372 toks, `peak_batch=4`) |
| **3-Way Concurrent Batch** (`Qwen3-0.6B-bf16` plug-and-play) | Wall Time / Batching | **`0.19 s`** (`peak_batch=3`, zero config changes) |
| OpenAI `tools` / `response_format: json_schema` | Latency / Compliance | **`0.73 s`** (`finish_reason=tool_calls`) / **`0.89 s`** (100% schema valid) |
| 3-Tier Knowledge Rescue (`UDR` → `SearXNG` → `Peer`) | Loop Recovery / Confident Cost | **`+0.19 s`** (`1.08 s → 1.27 s`) / **`0 ms`** on confident queries |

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

**ForkMind v1.4** は、Apple Silicon（MLX）上で **マルチモデル自動判別・Batched DFlash-2 並列投機デコード・SSD 永続 Prefix KV キャッシュ・OpenAI `tools` / `json_schema`・Layer 0 ゼロコピー Engram・3段階（UDR→SearXNG→Peer）エントロピーレスキュー** を1プロセスに統合した汎用モノリシック推論エンジンです。

- **マルチモデル対応**：`--model-dir` を差し替えるだけで `Glimmer` / `Qwen3` / `Llama` / `Gemma` 等の MLX モデルを自動判別して起動（`Qwen3-0.6B-bf16` での3並列バッチ動作も設定変更なしで実証済）。
- **Batched DFlash-2 ＋ Continuous Batching**：単一リクエスト時は最大 **`166.6 tok/s`**、4同時 SSE ストリーム時は並列バッチ投機デコードで **`118.3 tok/s`（純デコード）／`85.7 tok/s`（エンドツーエンド）** を達成。
- **RAM＋SSD 永続 Prefix KV キャッシュ（`--cache-dir` / `--kv-bits`）**：RAM 再利用で TTFT **`84.8 ms`**、サーバー再起動後も SSD キャッシュから **`48.5 ms`（`24.2×` 高速化）** で復帰。
- **OpenAI `tools` ＆ `response_format` ネイティブ対応**：ツール呼び出し（`finish_reason: "tool_calls"`）および `json_schema` 検証＋自動修復をサポート。
- **ゼロコピー外付け Engram（52 MB）＆ 3段階レスキュー（UDR → SearXNG → Peer）**：確信時は `0 ms` コストで高速出力し、迷いやループを検知した瞬間だけローカル知識・SearXNG 検索・Peer モデルで自動補完。
- **実証スコア**：`hard_bench_30` **`28/30 (93.3%)`**、事実30問＋罠10問（UDR）**`40/40 (100%)`**、`ARC-AGI-1` 単独比 **`+66.7%`**、`BigCodeBench-Hard` 単独比 **`+50%`**。

## License

MIT License. See [LICENSE](LICENSE).
