# ForkMind

**Monolithic Apple Silicon MLX Inference Engine + Agent Harness (v0.8)** — unifying cross-request KV-cache control, DFlash-2 block-parallel speculative decoding, zero-copy Engram grafting, GPU token-entropy monitoring, priority scheduling, and uncertainty-triggered knowledge rescue in a single Python/MLX process.

Instead of treating an LLM as an opaque HTTP black box, **ForkMind** directly couples inference internals (`KVCache` / `RotatingKVCache` snapshots, Layer-0 Engram hooks, and per-token GPU Shannon entropy) with speculative decoding and self-healing agent loops — enabling local 30B models (`Muse-Glimmer-1.5-30B QAT 4-bit + LoRA v4`) to deliver both **low-latency high-throughput serving (`85 ms` TTFT, up to `160 tok/s`)** and **cloud-competitive reasoning/factual reliability**.

---

## Key Capabilities

1. **Cross-Request Forkable Prefix KV Cache (`0.14 ms` fork, `85 ms` TTFT)**
   - Automatically caches shared system prompts and multi-turn prefixes across independent HTTP requests (`OrderedDict` LRU) and forks isolated GPU branches with **0 ms re-prefill** (`2,785`-token shared system prompt: `3.69 s` cold → `0.98 s` warm, `84.8 ms` TTFT on streaming).
   - Eliminated **63.8%–78.7%** of total prefill tokens across multi-branch benchmarks.
2. **DFlash-2 Block-Parallel Speculative Decoding + In-Memory LoRA Fusion (`54–160 tok/s`, 100% Lossless)**
   - Fuses LoRA adapters into quantized base weights in memory at load time (`2.3 s` startup) and quantizes draft linear layers to 4-bit in memory (`propose: 18.9 ms → 6.2 ms`).
   - **MoE-aware Adaptive Block Size (`6 ↔ 16`)** avoids wasted MoE expert loads on free-form prose while scaling up to 16-token parallel verification on structured JSON (`~54 tok/s`) and code (`~148–160 tok/s`).
   - Runs seamlessly on top of the Cross-Request Prefix KV Cache with true token-by-token SSE streaming.
3. **Zero-Copy Static Knowledge Engram (`52 MB` FP16 Adapter, ~0 ms Warm Overhead)**
   - Grafts `Qwen4-35B-A3B` Layer-1 PLE (`20.5B` 4-bit table via zero-copy `mmap`, `0 GB` extra VRAM) onto Layer 0 via a `147,295`-anchor aligned projection (`98.83%` readout Top-1) and M4-Sparse sentinel gate (`15.8×` true-vs-shuffled selectivity).
   - **Entropy-gated injection**: enriches prompt representations at prefill and boosts dynamically during decode only when GPU Shannon entropy rises (`"engram": "entropy" | "always" | "off"`).
4. **Entropy & Repetition-Loop Knowledge Rescue (`UDR` + Optional Peer Oracle)**
   - Monitors exact vectorized GPU Shannon entropy $H(p_t) = \log\sum e^{z_i} - \sum p_i z_i$ and degenerate n-gram repetition loops at every decode step — confident generations pay **0 ms** rescue cost.
   - When uncertainty spikes or a repetition loop occurs, automatically escalates:
     - **Tier 1**: Local hybrid BM25 + Japanese bigram index (`UDR`) grounded regeneration with `UNKNOWN` abstention fallthrough.
     - **Tier 2**: Optional OpenAI-compatible Peer Oracle endpoint (`--peer-url`) for seamless factual rescue.
5. **Priority Request Queue (`PriorityLock`)**
   - Supports per-request priority via JSON `"priority": "urgent"|"high"|"normal"|"low"|int` or HTTP header `X-ForkMind-Priority: high`, allowing latency-critical interactive requests to jump ahead of queued background tasks.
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

### Serving Throughput & Latency (`ForkMind v0.8`, Live HTTP/SSE)

| Workload | Metric | Result |
|---|---|---|
| Shared 2,785-token System Prompt (Warm Repeat) | Total Latency / Decode Speed | **`0.98 s`** / **`56.5 tok/s`** (`100%` KV cached) |
| Shared 2,785-token System Prompt (New User Turn, SSE) | TTFT / Decode Speed | **`84.8 ms`** TTFT / **`48.7 tok/s`** (`98.6%` KV cached) |
| Code Generation (`stream: true`, 160 tokens) | Decode Speed | **`148–160 tok/s`** (Adaptive DFlash-2, 100% lossless) |
| Degenerate Loop / High-Entropy Rescue | Recovery Latency | **`+0.19 s`** (`1.08 s → 1.27 s`, `0 ms` overhead on confident queries) |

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

- `engine.py`: `ForkMindEngine`, `KVSnapshot` (isolated MLX GPU array snapshots & cross-request LRU prefix cache), in-memory LoRA fusion, 4-bit adaptive DFlash-2 speculative streaming with vectorized per-token GPU Shannon entropy.
- `engram.py`: `ForkMindEngram` & `Qwen4PLEMmapBridge` — zero-copy `mmap` 4-bit N-gram lookup, causal UTF-8 suffix bridge, `52 MB` aligned Layer-0 projection, and entropy-gated injection.
- `rescue.py`: `KnowledgeRescue` & `PeerOracleClient` — GPU entropy spike & n-gram repetition-loop detector with Tier-1 UDR and Tier-2 OpenAI-compatible peer escalation.
- `harness.py`: `ForkMindHarness` — KV Cartridges, KV-Rollback self-healing decoder, entropy-triggered multi-branch verification + Python execution arbiter.
- `udr.py`: `HybridKnowledgeIndex` (BM25 + Japanese character-bigram) & `ForkMindUDR`.
- `server.py` / `cli.py`: Zero-dependency OpenAI-compatible HTTP/SSE server (`PriorityLock`, exact `usage.prompt_tokens_details.cached_tokens`, `/health`, `/v1/stats`) & CLI.

---

## 日本語サマリ

**ForkMind** は、Apple Silicon（MLX）上で **推論エンジンの内部状態（KVキャッシュ・GPUトークンエントロピー・Layer 0 Engram・DFlash-2 投機デコード）とエージェントハーネスを1プロセスに統合** した汎用モノリシック推論エンジンです。

- **クロスリクエスト Prefix KV キャッシュ＋真の SSE ストリーミング**：共通システムプロンプトを自動再利用し、Prefill を `0 ms` 化（TTFT **`84.8 ms`**、マルチブランチ全体で Prefill の `64〜79%` を削減）。
- **インメモリ LoRA 融合＋4bit Adaptive DFlash-2**：100%ロスレスのまま構造化 JSON で **`54〜57 tok/s`**、コーディングで **`148〜160 tok/s`** を実現。
- **ゼロコピー外付け Engram（52 MB）**：Qwen4 20.5B PLE を追加 VRAM ほぼゼロで Layer 0 に動的注入し、ウォーム時オーバーヘッド実質 `0 ms` で事実 NLL を改善。
- **エントロピー＆ループ検知レスキュー（UDR＋汎用 Peer Oracle）**：確信ある応答は `0 ms` コストで高速出力し、迷い（高エントロピー）や繰り返しループを検知した瞬間だけローカル知識検索または外部 Peer モデルへ自動エスカレーション。
- **優先度キュー（`PriorityLock`）**：`priority` / `X-ForkMind-Priority` で対話リクエストをバックグラウンド処理より優先実行。
- **実証スコア**：`hard_bench_30` **`28/30 (93.3%)`**、事実30問＋罠10問（UDR）**`40/40 (100%)`**、`ARC-AGI-1` 単独比 **`+66.7%`**、`BigCodeBench-Hard` 単独比 **`+50%`**。

## License

MIT License. See [LICENSE](LICENSE).
