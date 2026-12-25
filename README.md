# ForkMind

**Monolithic Apple Silicon MLX Inference Engine + Agent Harness** — unifying internal KV-cache control, GPU token-entropy monitoring, deterministic verification, and uncertainty-driven retrieval in a single process.

Instead of treating an LLM as an opaque HTTP black box, **ForkMind** directly couples inference internals (`KVCache` / `RotatingKVCache` snapshots & per-token GPU Shannon entropy) with agent control loops — enabling local 30B models (`Muse-Glimmer-1.5-30B QAT 4-bit + LoRA v4`) to match or beat cloud frontier models on hard reasoning, coding, and factual benchmarks.

---

## Key Capabilities

1. **Forkable Prefix KV Cache (`0.14 ms` fork vs `365 ms` prefill — `2,609×` faster, bit-exact parity)**
   - Prefills system prompts and task context once, snapshots GPU KV tensors (`KVSnapshot`), and forks isolated branches with **0 ms re-prefill**.
   - Eliminated **63.8%–78.7%** of total prefill tokens across multi-branch benchmarks.
2. **Pre-Baked KV Cartridges**
   - Compact task-specific system prompts (`coding`, `math`, `ja_schema`, `udr_qa`) are pre-baked into GPU KV memory once — avoiding long-system-prompt thinking suppression while mounting in `<1 ms`.
3. **GPU Token-Entropy Monitor & Automatic Gear-Shift**
   - Computes exact Shannon entropy $H(p_t) = \log\sum e^{z_i} - \sum p_i z_i$ directly on GPU logits at every decode step with zero extra forward passes.
   - Confident problems pass in a single fast `Think=OFF` pass; high-entropy spikes automatically trigger multi-branch **Gorilla vs. 5 Humans** verification + executable Python checking.
4. **KV-Rollback Self-Healing Decoder (`Verify-in-the-Loop`)**
   - When deterministic verification fails (unit tests, ARC-AGI training grids, JSON/CP932 schema checks, or cross-model adversarial tests), ForkMind **rolls back the KV cache to `S0`** — completely erasing the failed attempt — and injects only a compact 1-line Negative Constraint before re-decoding from a clean context.
5. **Mid-Generation Uncertainty-Driven Retrieval (`ForkMind UDR`)**
   - Pauses decoding mid-stream when GPU entropy spikes on a factual entity, queries an in-memory hybrid BM25 + Japanese bigram index (`<2 ms`), performs KV-Rollback to inject verified evidence (or an abstention guard if unverified), and resumes cleanly.
6. **Zero-Dependency OpenAI-Compatible Server & CLI**
   - Exposes `/v1/models`, `/v1/chat/completions` (JSON + SSE streaming), `/v1/knowledge/index`, and `/v1/stats` for drop-in use with `pi`, `OpenCode`, and the OpenAI Python SDK.

---

## Verified Benchmarks (`Muse-Glimmer-1.5-30B QAT 4-bit + LoRA v4`, Apple M5 Max)

All evaluations are strictly zero-leak (no hidden benchmark tests are ever accessed by the solver).

| Benchmark | Standalone (`Glimmer 1.5 v4`) | **ForkMind** | Highlight |
|---|---:|---:|---|
| **`hard_bench_30`** (30 multi-axis tasks) | `27/30 (90.0%)` | **`28/30 (93.3%)`** | Beats cloud `claude-haiku-5-5` (`27/30`) & `gpt-6-luna` (`26/30`); **4/5 categories 100%** (`math 6/6`, `bugfix 5/5`, `longctx 5/5`, `ja_schema 4/4`); `78.7%` prefill saved |
| **Factual 30 + Hallucination Traps 10 (`UDR`)** | `28/40 (70.0%)`<br>(Fact `19/30`, Trap `9/10`) | **`40/40 (100.0%)`**<br>(Fact `30/30`, Trap `10/10`) | **100% EN+JA factual accuracy**, **0% hallucination**, 100% entropy recall on missed facts & fake entities |
| **`ARC-AGI-1` Public Eval (20 tasks, text-only)** | `3/20 (15.0%)` | **`5/20 (25.0%)`**<br>(union `6/20 = 30.0%`) | **`+66.7%` relative lift** via Train-Grid deterministic verifier + KV-Rollback (`66.5%` prefill saved) |
| **`BigCodeBench-Hard` (20 tasks, cross-model)** | `2/20 (10.0%)` | **`3/20 (15.0%)`** | **`+50%` relative lift** via Cross-Model Adversarial Review (`Glimmer 1.5` × `Qwen4-35B`) breaking same-model blind spots |

---

## Quick Start

```bash
git clone https://github.com/tak633b/forkmind.git
cd forkmind
pip install -e .

# 1. Start OpenAI-compatible server (optional --knowledge-dir for UDR)
python server.py --host 127.0.0.1 --port 18945 --knowledge-dir ./docs

# 2. Call via curl or any OpenAI SDK (modes: forkmind, forkmind-fast, forkmind-udr, forkmind-deep)
curl http://127.0.0.1:18945/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"forkmind","messages":[{"role":"user","content":"Compute the number of derangements of 5 items."}]}'

# 3. Single CLI query
python cli.py ask "日本の最高裁判所が所在する町名は？" --mode udr --knowledge-dir ./docs
```

---

## Architecture Overview

- `engine.py`: `ForkMindEngine`, `KVSnapshot` (isolated MLX GPU array snapshots & `<1 ms` forks), `GenerateResult` with real-time GPU Shannon entropy.
- `harness.py`: `ForkMindHarness` — KV Cartridges, KV-Rollback self-healing decoder, entropy-triggered Gorilla-vs-5 branched verification + Python execution arbiter.
- `udr.py`: `HybridKnowledgeIndex` (BM25 + Japanese character-bigram) & `ForkMindUDR` (mid-generation entropy trigger + KV-Rollback evidence injection + abstention guard).
- `server.py` / `cli.py`: Zero-dependency OpenAI-compatible HTTP/SSE server & CLI.

---

## 日本語サマリ

**ForkMind** は、Apple Silicon（MLX）上で **推論エンジンの内部状態（KVキャッシュ・GPUトークンエントロピー）とエージェントハーネスを1プロセスに統合** したモノリシック推論エンジンです。

- **Forkable KV Cache**：Prefill `365ms` → Fork **`0.14ms`（約2,600倍速・ビット完全一致）**。全Prefillの `64〜79%` を削減。
- **GPUエントロピー自動ギアチェンジ＆KVロールバック**：生成中の迷い度をGPU上で直接監視し、失敗時はKVを巻き戻して1行の負の制約だけでやり直し。
- **迷い検知リトリーバル（UDR）**：確信ある回答は検索ゼロで流し、迷った瞬間だけローカル知識を引いてKVロールバック注入。日英長尾事実30問＋捏造トラップ10問で **`40/40 (100%)`** を達成。
- **`hard_bench_30` で `28/30 (93.3%)`**（ローカル30B単体でクラウド `claude-haiku-5-5` `27/30` 超え）、**`ARC-AGI` で単独比 `+66.7%`** を実証。

## License

MIT License. See [LICENSE](LICENSE).
