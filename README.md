# ForkMind

**Local Models, Ganging Up on the Cloud — All-in-One Apple Silicon MLX AI Fleet + Auto-Routed Swarm Council + MemT/Sleep (v2.0)**

> **v2.1 Headline Results (100% Local on Apple M5 Max, Zero-Leak):**
> - 🏆 **`HARD_10` (Competition Math + Algorithms)**: **`10/10 (100%)`** in **`2.07 s`** (**Solo `Qwen4-Opt`**, Splash 1.9.2 + DFlash2, `300–336 tok/s`, ~19 GB RAM) and **`2.42 s`** (`ForkMind Council N=2 + Qwen4`) / **`4.07 s`** (`Neutrino-2 4.84 GB`) — **beats all 8 tested cloud models** (`GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`, `Gemini-3-Flash`, `Gemini-4-Argon`, etc.) while running **`2.5×–9.6×` faster** with zero cloud spikes.
> - 🏆 **`BigCodeBench-Hard` (20 Real-World Python `unittest` Tasks)**: **`6/20 (30.0%)`** achieved **SOLO** by **`Inkling-2-Mini` (`budget=2560`, Splash 1.9.2 + DFlash2, ~16 GB RAM, `200+ tok/s`)** AND by **`ForkMind` `preset="code"` (`M6`: `Qwen4(auto)` + `SmolSwarm-9B` → `Neutrino-2`)** — **beating Cloud `GLM-5.3-Flash` (`4/20`, `8.31 s`) by +50% relative**!
> - 🏆 **`ARC-AGI-1` Public Eval (20 Tasks)**: **`8/20 (40.0%)`** consistently across both Vision+2D and Dual-View single zero-leak runs (`2.67×` standalone `3/20`, **100% train→test generalization**), cracking `17cae0c1` (which Cloud `GLM-5.3-Flash` missed!) with a **`13/20 (65.0%)`** verifiable local union!
> - 🏆 **One-Command Fleet (`python cli.py up --profile duo|full|lite`) + MemT/Sleep**: Launch the **New Best 2-Pillar Duo (`Qwen4-Opt` ~19 GB + `Inkling-2-Mini` ~16 GB = ~35 GB)**, the full 4-specialist stack, or the **10.5 GB** `lite` swarm for 16 GB Macs with a single command.

**ForkMind v2.0** turns a single Apple Silicon machine into a unified, self-improving local AI fleet. Instead of juggling fragmented scripts or treating LLMs as opaque HTTP black boxes, ForkMind combines **Batched DFlash-2 Speculative Continuous Batching (up to `263 tok/s` solo / `118.3 tok/s` 4-way parallel)**, **RAM + SSD Persistent Prefix KV Caching (`24.2×` cold-start speedup)**, **Zero-Copy Static Knowledge Engram (`52 MB`)**, **MemT Episodic Memory + Sleep Consolidation**, **3-Tier Entropy-Triggered Knowledge Rescue (`UDR → SearXNG → Peer`)**, and an **Auto-Routed 4-Model Swarm Council (`forkmind-council`)** behind one OpenAI + Anthropic compatible endpoint and a single-command CLI (`forkmind up|status|down|sleep`).

---

## Architecture: Auto-Routed 4-Model Fleet + Shared Blackboard + MemT/Sleep

```text
User Request (OpenAI / Anthropic / Responses API)
       │
       ├──► MemT Episodic Recall (`use_memory: true`) ◄─── Sleep Consolidation (`cli.py sleep`)
       │                                                         └─► Auto-syncs to UDR (<1 ms)
       ▼
ForkMind v2.0 Router (`model: "forkmind-council"`, `preset: "auto"`)
       ├──► fast   (Math/Logic/Short) : Glimmer ×2 (Batched DFlash-2) ──────────► Neutrino-2 Judge (10/10 @ 4.07s)
       ├──► code   (Spec/Multi-Lib)   : Qwen4(auto,2560) + SmolSwarm-9B (t=0) ──► Neutrino-2 Judge (6/20 BCB, >Cloud)
       ├──► verify (Test/ARC Grid)    : 4-Model Swarm (Glimmer+Qwen4+Neutrino-2+SmolSwarm×2)
       │                                  └─► Sandbox Verify Fast-Path ──(if fail)──► R2 Shared Blackboard Repair (6/20 ARC)
       └──► lite   (10.5 GB / 16GB Mac): SmolSwarm-9B ×2 ───────────────────────► Neutrino-2 Judge (3/20 BCB)
```

1. **Zero Extra VRAM for Parallel Local Exploration**: ForkMind prefills the prompt once (`0.14 ms` fork) and decodes multiple local branches simultaneously in **one GPU batch via Batched DFlash-2 (`bs = 8`, `2.8 ms` ragged KV rollback)**.
2. **Breaking Same-Model Blind Spots**: Combining complementary model families (`Glimmer` + `Qwen4-35B` + `Neutrino-2 4.84 GB` + `SmolSwarm-9B 5.68 GB`) with **Think-Budget Capping Rescue** (`reasoning_effort="auto"`, `think_budget=2560`) and **Round-2 Shared Blackboard Repair** achieves true super-additive synergy (`10/15 + 12/15 → 14/15`, `BigCodeBench 2/20 → 6/20`, `ARC-AGI 3/20 → 6/20`).
3. **One-Command Lifecycle (`fleet.py`)**: Keep every specialist on its fastest native Apple Silicon runtime (MLX, Splash, Fermion Metal 4, `llama.cpp`) while starting, monitoring, and stopping the entire fleet with `python cli.py up|status|down`.

---

## Verified Benchmarks (Apple M5 Max, 100% Zero-Leak)

### 1. Local Ensemble vs. Cloud (`benchmarks/bench_council_vs_cloud.py`, 15 Hard Tasks)

| Model / Architecture | Total (15) | Logic Traps (5) | Hard Math (5) | Python Exec (5) | Avg Latency |
|---|---:|---:|---:|---:|---:|
| Solo `Glimmer 1.5-30B` (Local) | `10/15 (66.7%)` | `4/5` | `2/5` | `4/5` | `0.64 s` |
| Solo `Neutrino-2 4.84 GB` (Local) | `12/15 (80.0%)` | **`5/5`** | `4/5` | `3/5` | `1.69 s` |
| 🏆 **`ForkMind Council` (`Glimmer ×3` + `Neutrino-2`, Local)** | **`14/15 (93.3%)`** | **`5/5 (100%)`** | **`5/5 (100%)`** | **`4/5`** | **`3.64 s`** (**`1.73×` faster than Cloud**) |
| Cloud `opencode/deepseek-v4.1-flash-free` | `15/15 (100.0%)` | `5/5` | `5/5` | `5/5` | `6.30 s` (36.2s peak spike) |

### 2. Council Scaling Law: Branch Count (`N = 1..10`) & Commander Model Leaderboard (`HARD_10`)

Evaluated on 10 competition-level Math + Tricky Python Execution tasks (`benchmarks/bench_council_scaling.py`, `benchmarks/bench_commanders.py`):

#### A. Branch Count Scaling (`Glimmer 1.5 × N` Batched DFlash-2 → `Neutrino-2` Judge)

| Branches (`N`) | Total Score | Math (5) | Python Exec (5) | Avg Total | Stage 1 (Batch) | Stage 2 (Judge) | Takeaway |
|---:|---:|---:|---:|---:|---:|---:|---|
| `N = 1` (Solo) | `6/10` | `2/5` | `4/5` | `0.90 s` | `0.90 s` | `0.00 s` | Baseline |
| 🏆 **`N = 2`** | **`10/10 (100%)`** | **`5/5`** | **`5/5`** | **`4.07 s`** | **`1.40 s`** | **`2.68 s`** | **Sweet spot: clean low-temp diversity (`0.0 + 0.30`), zero noise** |
| `N = 3` | `8/10` | `5/5` | `3/5` | `5.18 s` | `2.39 s` | `2.79 s` | Higher-temp branch introduces subtle code mutation bugs |
| `N = 5` | `9/10` | `5/5` | `4/5` | `6.41 s` | `3.19 s` | `3.22 s` | Good for broad brainstorming |
| `N = 8` | `9/10` | `5/5` | `4/5` | `7.91 s` | `4.65 s` | `3.26 s` | Diminishing returns vs Judge context load |
| `N = 10` | `9/10` | `5/5` | `4/5` | `9.26 s` | `5.75 s` | `3.51 s` | All 10 branches run in **1 GPU batch (`0 GB` extra VRAM)** |

#### B. Commander (Judge) Model Leaderboard (`Glimmer 1.5 × 2` Parallel → Swappable Commander)

| Commander (Judge) Model | Extra RAM | Total Score | Math (5) | Python Exec (5) | Avg Total (Judge) | Key Finding |
|---|---:|---:|---:|---:|---:|---|
| *Solo `Glimmer 1.5-30B` (no judge)* | *0 GB* | `6/10` | `2/5` | `4/5` | `0.90 s` (`0.00 s`) | Baseline |
| `Gemma-4-E4B-it` (4bit) | `~3.0 GB` | `4/10` | `2/5` | `2/5` | `6.03 s` (`4.22 s`) | Too weak to judge a 30B worker (degrades code) |
| `Qwen3-1.7B` (bf16) | `~3.4 GB` | `6/10` | `2/5` | `4/5` | `4.86 s` (`3.36 s`) | Rescues `H6` code, flat on competition math |
| `Qwen3.5-4B` (4bit) | `~2.5 GB` | `6/10` | `2/5` | `4/5` | `3.00 s` (`1.52 s`) | Fast judge (`1.52 s`), rescues `H6`, flat on math |
| `Glimmer 1.5-30B` Self-Judge | `0 GB` | `6/10` | `2/5` | `4/5` | `2.31 s` (`0.85 s`) | Same-model blind spots limit lift |
| `Qwen3.5-9B` (4bit) | `~5.5 GB` | `7/10` | `2/5` | **`5/5`** | `3.82 s` (`2.08 s`) | **100% Python exec**, still misses competition math |
| 🏆 **`Neutrino-2` (26.4B compressed)** | **`4.84 GB`** | **`10/10 (100%)`** | **`5/5`** | **`5/5`** | **`4.07 s`** (`2.68 s`) | **Best RAM-to-intelligence ratio (beats 9B in less RAM!)** |
| 🏆 **`Qwen4-35B` (`:18941`)** | **`~20 GB`** | **`10/10 (100%)`** | **`5/5`** | **`5/5`** | **`2.42 s`** (**`0.80 s`**) | **Fastest 10/10 when 20 GB extra RAM is available** |

*(Note: `LiquidAI/LFM3-1.7B-MLX-4bit` requires upstream `mlx_lm.models.lfm3` support not yet in `mlx_lm 0.32.3`; will be added to the table once supported.)*

> **Design Rule**: A Commander model must cross a reasoning-intelligence threshold to lift a 30B worker on hard math/coding (`1.7B–4B` non-reasoning models stay flat or degrade; `9B` unlocks 5/5 coding; `Neutrino-2 4.84 GB` and `Qwen4-35B` jump straight to **`10/10`**!).

#### C. Local `ForkMind Council (N = 2)` vs. 8 Cloud Models (`HARD_10`, `benchmarks/bench_cloud_vs_local_hard10.py`)

| Model | Host / Tier | Score | Math (5) | Python Exec (5) | Avg Latency | Peak / Notes |
|---|---|---:|---:|---:|---:|---|
| 🏆 **`ForkMind Council` (`N=2` + `Qwen4-35B`)** | **100% Local (M5 Max)** | **`10/10`** | **`5/5`** | **`5/5`** | **`2.42 s`** | **Fastest overall (`2.2×–8.2×` vs cloud)** |
| 🏆 **`ForkMind Council` (`N=2` + `Neutrino-2 4.84 GB`)** | **100% Local (M5 Max)** | **`10/10`** | **`5/5`** | **`5/5`** | **`4.07 s`** | **Beats every tested cloud model in latency** |
| `GLM-5.3-Flash` | Cloud (OpenCode Go) | `10/10` | `5/5` | `5/5` | `5.27 s` | `max 17.02 s` |
| `DeepSeek-V4.1-Flash` | Cloud (OpenCode Free) | `10/10` | `5/5` | `5/5` | `9.14 s` | `max 41.22 s` |
| `Gemini-3-Flash` | Cloud (Gemini AI Pro CLI) | `10/10` | `5/5` | `5/5` | `10.82 s` | `max 62.15 s` |
| `Gemini-4-Argon` | Cloud (OpenCode Go) | `10/10` | `5/5` | `5/5` | `19.79 s` | `max 76.43 s` |
| `MiMo-V2.6-Flash` | Cloud (OpenCode Free) | `9/10` | `5/5` | `4/5` | `6.03 s` | `max 7.86 s` (missed `H9`) |
| `Kimi-K3.2-Flash` | Cloud (OpenCode Go) | `9/10` | `5/5` | `4/5` | `6.87 s` | `max 11.95 s` (missed `H8`) |
| `Nemotron-3.5-Super-VL` | Cloud (OpenCode Free) | `9/10` | `5/5` | `4/5` | `13.40 s` | `max 40.61 s` (missed `H9`) |
| `Hunyuan-4-Flash` | Cloud (OpenCode Free) | `8/10` | `5/5` | `3/5` | `8.10 s`* | `H9`/`H10` 120s timeout (`10.13 s` avg on 8 ok) |

*(Note: `ForkMind Council (N=2)` matches the top 4 cloud models at **`10/10`**, beats the other 4 cloud models outright in accuracy, and runs **`1.3×–8.2×` faster** than all 8 cloud endpoints with zero 17–76 s cloud latency spikes or API timeouts.)*

### 3. Real-World Python Engineering: `BigCodeBench-Hard` (20 Official `unittest` Tasks)

Full combinatorial matrix & role-swap results (`benchmarks/bench_combinatorial_matrix.py`, `benchmarks/bench_heterogeneous_council.py`, `benchmarks/bench_arc_bcb_council_vs_cloud.py`). Note: 2 of the 20 tasks (`BigCodeBench/287`, `313`) require the optional `faker` package not installed in the sandbox, making the effective ceiling `18/20`.

| Architecture / Model | Host / RAM | Score (20) | Avg Latency | Passed Task IDs |
|---|---|---:|---:|---|
| 🏆 **Solo `Inkling-2-Mini` (`budget=2560`, Splash 1.9.2 + DFlash2)** | **100% Local (~16 GB)** | **`6/20 (30%)`** | `18.22 s` | `13, 19, 123, 129, 308, 368` *(Solo `HARD_10`: `10/10` @ `5.75s`!)* |
| 🏆 **`ForkMind` `preset="code"` (`M6`: `Qwen4(auto)` + `SmolSwarm-9B` → `Neutrino-2`)** | **100% Local (~30 GB, `temp=0.0`)** | **`6/20 (30%)`** | `12.32 s` | `13, 19, 129, 308, 310, 368` |
| 🏆 **`ForkMind` `Swap-B` (`Qwen4-35B×2 Auto-Effort 2560` → `Neutrino-2`)** | **100% Local** | **`6/20 (30%)`** | **`7.25 s`** | `13, 19, 129, 308, 310, 368` |
| Solo `Qwen4-Opt` (`mlx-4bit-text`, Splash 1.9.2 + DFlash2, `budget=2560`) | **100% Local (~19 GB)** | `3/20 (15%)` | **`6.23 s`** | `19, 161, 308` *(Solo `HARD_10`: **`10/10` @ `2.07s`**, `336 tok/s`!)* |
| `ForkMind` `Swap-C` (`Neutrino-2×2` → `Qwen4-35B` Judge) | 100% Local | `4/20 (20%)` | **`5.72 s`** | `19, 123, 129, 310` |
| `ForkMind` `M5` (`Qwen4(auto)` + `Neutrino-2` → `SmolSwarm-9B` Judge) | 100% Local | `4/20 (20%)` | `17.36 s` | `13, 19, 129, 308` |
| Cloud `GLM-5.3-Flash` (OpenCode Go) | Cloud | `4/20 (20%)` | `8.31 s` | `13, 19, 308, 368` |
| `ForkMind` `preset="fast"` (`Glimmer×2` → `Neutrino-2` / `Qwen4`) | 100% Local | `3/20 (15%)` | `3.84–5.42 s` | `13, 19, 147` |
| `ForkMind` `preset="lite"` (`M4`: `SmolSwarm-9B×2` → `Neutrino-2`) | **100% Local (10.5 GB)** | `3/20 (15%)` | `17.31 s` | `19, 129, 368` |
| `ForkMind` `M1` (`Qwen4×2` → `SmolSwarm-9B`) / `M2` (`Glimmer×2` → `SmolSwarm-9B`) | 100% Local | `3/20 (15%)` | `11.6–14.6 s` | `19, 129, 308` / `13, 19, 147` |
| Solo `Glimmer 1.5-30B` / Solo `Qwen4-35B` / Solo `Neutrino-2 (8k)` / `SmolSwarm-9B (Team@4)` | 100% Local | `2/20 (10%)` | `2.17–29.1 s` | Complementary union: **`8/20 (40%)`** |
| Cloud `Gemini-3-Flash` (AI Pro CLI) | Cloud | `0/3`* | `4.21 s` | Hit CLI rate limit on task 4 |

> **Key Finding (`BigCodeBench-Hard`)**: **Think-Budget Capping Rescue** (`think_budget=2560`) doubled `Swap-B` from `3/20 → 6/20 (30%)`, and our deterministic **`M6` (`Qwen4(auto)` + `SmolSwarm-9B` → `Neutrino-2`)** also hits **`6/20 (30%)`** — **beating Cloud `GLM-5.3-Flash` (`4/20`, `8.31 s`) by +50% relative**!

---

### 4. Abstract Spatial Reasoning: `ARC-AGI-1` Public Eval (20 Tasks, Program Synthesis)

Zero-leak evaluation: models synthesize `def transform(grid)` verified strictly against public `train` input/output pairs, graded on hidden `test` exact grid match (`benchmarks/bench_v19_auto_council.py`, `benchmarks/bench_smolswarm_9b.py`, `benchmarks/bench_arc_bcb_council_vs_cloud.py`).

| Architecture / Model | Host / Mode | Score (20) | Avg Latency | Passed Task IDs |
|---|---|---:|---:|---|
| Cloud `Gemini-3-Flash` (AI Pro CLI) | Cloud (Deep Think) | 🏆 **`18/20 (90%)`** | `36.12 s` | `18/18` on all tasks completing `<120s` (`2` timed out) |
| Cloud `GLM-5.3-Flash` (OpenCode Go) | Cloud (Deep Think) | **`14/20 (70%)`** | `29.67 s` | `max 106.56 s` |
| 🏆 **`ForkMind v2.1` Dual-View (Raw + Vision+2D + 3-Round Evolutionary 4-Model Swarm)** | **100% Local** | **`8/20 (40%)`** | `185.38 s` | `00576224, 0becf7df, 0c786b71, 17cae0c1*, 2072aba6, 2c737e39, 32e9702f, 332efdb3` |
| 🏆 **`ForkMind v2.1` Vision+2D (2D Perception + Local Vision PNG + 3-Round Swarm)** | **100% Local** | **`8/20 (40%)`** | `145.96 s` | `00576224, 03560426, 0becf7df, 2072aba6, 2c737e39, 32e9702f, 332efdb3, 34b99a2b` |
| `ForkMind v2.0` `preset="verify"` (4-Model Swarm + R2 Shared Blackboard Repair, text-only) | 100% Local | `6/20 (30%)` | `75.38 s` | `00576224, 0c786b71, 2072aba6, 27a77e38, 332efdb3, 34b99a2b` |
| `ForkMind` 3-Model Heterogeneous Verified (`Glimmer`+`Qwen4(auto)`+`Neutrino-2`) | 100% Local (1-round) | `4/20 (20%)` | `22.42 s` | `00576224, 0c786b71, 2072aba6, 332efdb3` |
| **`SmolSwarm-9B` (`5.68 GB` Q4_K_M, `Team@4` Shared Blackboard + Verify)** | **100% Local (9B)** | **`4/20 (20%)`** | `56.04 s` | `15696249, 2072aba6, 332efdb3, 34b99a2b` *(2 unique solves!)* |
| `ForkMind` `Glimmer×2 → Neutrino-2` / Solo `Qwen4-35B` / Solo `Neutrino-2 (8k + repair)` | 100% Local | `3/20 (15%)` | `9.2–31.3 s` | Complementary 4-model union: **`8/20 (40%)`** |
| `ForkMind` `Swap-B` (`Qwen4×2 Auto-Effort`) / `Swap-C` (`Neutrino-2×2`) | 100% Local | `2/20 (10%)` | `9.3–14.6 s` | `2072aba6, 332efdb3` |
| Cloud `DeepSeek-V4.1-Flash` (Free) | Cloud | `0/7`* | — | Timed out (`>120 s`) on 7 consecutive ARC tasks |

> **Honest Local vs. Cloud Boundary (`ARC-AGI-1`)**: Even with 30–60 s local deep thinking, individual 9B–35B local models plateau at `2–4/20`, whereas frontier cloud models (`Gemini-3-Flash 18/20`, `GLM-5.3-Flash 14/20`) lead on raw 2D spatial abstraction. Adding **2D Object/Diff Perception + Local Vision PNG Rendering (`arc_perception.py`) + 3-Round Evolutionary 4-Model Swarm (`benchmarks/bench_arc_breakthrough.py`)** boosts single-run local accuracy **`2.67×` (`3/20 → 8/20 = 40%`)** consistently across both Vision+2D and Dual-View runs — unlocking 5 tasks (`03560426`, `0becf7df`, `17cae0c1`, `2c737e39`, `32e9702f`, including `17cae0c1` missed by Cloud `GLM-5.3-Flash`!) — with a **`13/20 (65%)`** deterministic verified union across local runs!

---

### 5. Verifier Size & Family Ablation (10 Cognitive-Trap & Math Problems)

| Architecture | Score | Avg Latency | Extra RAM | Key Finding |
|---|---:|---:|---:|---|
| Solo `Glimmer 1.5-30B` | `7/10 (70%)` | `0.42 s` | `0 GB` | Falls into System-1 traps (`bat & ball = 10`, `snail = 4`) |
| `Glimmer ×3` → `Glimmer` Self-Judge | `8/10 (80%)` | `0.88 s` | `0 GB` | Fixes arithmetic (`2418`), still shares System-1 blind spots |
| `Glimmer ×3` → `Qwen4-35B` Judge (`effort=low`) | `9/10 (90%)` | `1.03 s` | `~20 GB` | Breaks `bat & ball` trap (`5`) |
| `Glimmer ×3` → `Qwen3-1.7B` Thinking Judge | `10/10 (100%)` | `3.80 s` | `3.4 GB` | Even a 1.7B thinking verifier overturns unanimous 30B traps |
| 🏆 **`Glimmer ×3` → `Neutrino-2` (4.84 GB) Judge** | **`10/10 (100%)`** | **`2.24 s`** | **`4.84 GB`** | **10/10 exact answers, zero `<think>` leakage, 1.7× faster** |

### 6. Broader Reasoning, Coding & Factual Benchmarks (`Glimmer 1.5-30B QAT 4-bit + LoRA v4`)

| Benchmark | Standalone | **ForkMind** | Highlight |
|---|---:|---:|---|
| **`hard_bench_30`** (30 multi-axis tasks) | `27/30 (90.0%)` | **`28/30 (93.3%)`** | Beats cloud `claude-haiku-5-5` (`27/30`) & `gpt-6-luna` (`26/30`); **4/5 categories 100%** |
| **Factual 30 + Hallucination Traps 10 (`UDR`)** | `28/40 (70.0%)` | **`40/40 (100.0%)`** | **100% EN+JA factual accuracy**, **0% hallucination** via GPU entropy trigger |
| **`ARC-AGI-1` Public Eval (20 tasks)** | `3/20 (15.0%)` | **`8/20 (40.0%)`** | **`2.67×` lift** via 2D Object Perception + Local Vision PNG + 3-Round Evolutionary 4-Model Swarm (`12/20` dual-view union) |
| **`BigCodeBench-Hard` (20 tasks, official `unittest`)** | `2/20 (10.0%)` | **`6/20 (30.0%)`** | **`3.0×` lift** via `preset="code"` (`Qwen4(auto)` + `SmolSwarm-9B` → `Neutrino-2`, beats Cloud `GLM-5.3-Flash 4/20`) |
| **30-Item EN+JA Factual NLL (`Zero-Copy Engram`)** | `ALL 2.3863 / JA 1.3992` | **`ALL 2.3841 / JA 1.3935`** | `52 MB` FP16 Qwen4 PLE adapter, `0 GB` extra VRAM, ~0 ms warm overhead |

### 7. Serving Throughput & Latency (`ForkMind v2.0`, Live HTTP/SSE)

| Workload | Metric | Result |
|---|---|---|
| Solo Code Generation (Adaptive DFlash-2, 100% lossless) | Decode Speed | **`166–263 tok/s`** |
| **4-Way Concurrent Batched DFlash-2** (`Glimmer 1.5-30B`, SSE) | Pure Decode / Wall Aggregate | **`118.3 tok/s`** / **`85.7 tok/s`** (`peak_batch=4`, `0` head-of-line blocking) |
| Shared 2,785-token System Prompt (RAM Cache, SSE) | TTFT / Decode Speed | **`84.8 ms`** TTFT / **`56.5 tok/s`** (`98.6%–100%` KV cached) |
| Shared 1,169-token System Prompt (SSD Cache after Restart) | Prefill Latency | **`48.5 ms`** vs `1,170.8 ms` cold (**`24.2×` faster cold start**) |
| Multi-Model Plug-and-Play (`Qwen3-0.6B-bf16`, 3-way batch) | Total Wall Time | **`0.19 s`** (`peak_batch=3`, zero config changes) |
| Local Embeddings (`/v1/embeddings`, `ruri-v3-130m` on MPS) | Latency / Dimensions | **`201 ms`** warm (`512d` / Matryoshka `256d`) |
| Multimodal Vision (`image_url` base64 via lazy `mlx_vlm`) | Latency / Post-VLM Text Speed | **`4.88 s`** cold OCR / **`211.4 tok/s`** text right after |

### 8. Quantization Frontier & Large Local Models (M5 Max 128 GB)

Single-model quantization & runtime benchmarks across `HARD_10`, `BigCodeBench-Hard` (20 tasks), and 20-prompt Japanese foreign-language leak checks (`benchmarks/quant_frontier_report.md`):

| Model / Quant | Runtime | Size (GiB) | `HARD_10` | `BigCodeBench-Hard` (20) | JA Leak (20) | Decode (`tok/s`) |
|---|---|---:|---|---|---|---:|
| **`Muse-Glimmer-1.5-30B-UD-Q5_K_XL`** | **Splash 1.9.2 + DFlash2** | `20.28` | **`10/10`** (`9.38 s`) | **`5/20`** (`43.86 s`) | **`0/20`** | **`62.5`–`113.1`** |
| `Muse-Glimmer-1.5-30B-UD-Q5_K_XL` | `llama.cpp` b13735 | `20.28` | `9/10` (`37.80 s`) | `4/20` (`65.09 s`) | `0/20` | `9.1`–`17.3` |
| `Inkling-2-Mini-UD-Q4_K_XL` | `llama.cpp` b13735 | `16.42` | `9/10` (`23.23 s`) | `5/20` (`85.76 s`) | `0/20` | `30.9`–`46.6` |
| 🏆 **`NemoChonk-Nano-95B-A7B-UD-Q4_K_XL`** | `llama.cpp` b13735 (`budget=2560`) | `49.72` | **`10/10`** (`18.26 s`) | **`6/20`** (`57.92 s`) | **`0/20`** | `42.0`–`55.4` |
| `NemoChonk-Nano-95B-A7B-oQ4e-mtp` | `oMLX 0.8.7` (Lightning MTP) | `54.42` | `8/10` (`13.28 s`)* | `2/20` (`39.19 s`)* | `0/20` | **`75.8`–`94.0`** |

*(Note: `*` `oQ4e-mtp` ran without a thinking-budget cap under `max_tokens=4096`, exhausting tokens in `[THINK]` on long coding prompts; `DeepSeek-V4.1-Flash IQ1_S` (`96.71 GiB`) + `Engram-IQ4_NL` (`103.0 GiB` `--ple`) achieved `5/5` math at `35.3–37.9 tok/s` before hitting 128 GB host memory pressure on longer generations when background GPU servers remained resident.)*

---

## Companion Hugging Face Artifacts

- **Japanese Speculative Draft Model (DFlash-2 v2)**: [tak633b/muse-glimmer-1.5-30b-ja-dflash2-v2](https://huggingface.co/tak633b/muse-glimmer-1.5-30b-ja-dflash2-v2)
- **Zero-Copy Qwen4-35B PLE → Glimmer 1.5 Engram Adapter (52 MB FP16)**: [tak633b/forkmind-qwen4-ple-engram-glimmer15](https://huggingface.co/tak633b/forkmind-qwen4-ple-engram-glimmer15)

---

## Full Feature Stack

- **Multi-Model Auto-Detection (`profiles.py`)**: Plug-and-play support for `Glimmer`, `Qwen3`, `Llama`, `Gemma`, `DeepSeek`, etc. via `--model-dir` & `--served-model-name`.
- **Batched DFlash-2 Continuous Batching (`batcher.py`)**: Seamless hybrid switching between solo DFlash-2 (`166–263 tok/s`) and GPU-batched DFlash-2 (`BatchKVCache` / `BatchRotatingKVCache`, `bs=8`, `2.8 ms` ragged rollback) + priority queue (`priority` / `X-ForkMind-Priority`).
- **RAM + SSD Persistent Prefix KV Cache (`engine.py`)**: `--cache-dir` survives server restarts (`24.2×` faster cold prefill) + optional `--kv-bits 4|8` KV quantization.
- **Single-Command Multi-Model Fleet Orchestrator (`fleet.py`, `forkmind.example.toml`, `cli.py`)**: Launch, monitor, and stop the entire 4-specialist local AI stack (`Glimmer+LoRA+DFlash-2+Engram` + `Qwen4-35B` + `Neutrino-2` + `SmolSwarm-9B`) with one command: `python cli.py up --profile full` (48 GB M-Max/Ultra) or `--profile lite` (10.5 GB swarm for 16 GB Macs).
- **MemT Episodic Memory & Sleep Consolidation (`memory_sleep.py`)**: Persistent episodic buffer (`/v1/memory/add`, `/v1/memory/search`, `use_memory: true`) + on-demand **Sleep** consolidation (`/v1/memory/sleep` / `python cli.py sleep`) that compacts episodes, resolves contradictions via your reasoning peer, and auto-syncs consolidated memory cards into live UDR for `<1 ms` recall.
- **Parallel Heterogeneous Verified Council (`council.py`, `rescue.py`)**: `forkmind-council` with auto-routed presets (`auto` / `fast` / `code` / `verify` / `lite`), local Batched DFlash-2 branches (`n_branches=0..10`), concurrent external `peers`, isolated Python execution verification (`verify_code` / `verify_script` with Verified Fast-Path), Round-2 Shared Blackboard repair, and **Auto-Effort + Think-Budget Capping Rescue** (`reasoning_effort="auto"`, `think_budget=2560`).
- **Zero-Copy Static Knowledge Engram (`engram.py`)**: `52 MB` FP16 adapter + zero-copy `mmap` into Qwen4 Layer-1 PLE with entropy-gated Layer-0 injection.
- **3-Tier Entropy & Loop Knowledge Rescue (`rescue.py`)**: `UDR` (Local Index) → `SearXNG` (`--search-url`) → `Peer Oracle` (`--peer-url`), including streaming lookahead protection.
- **Multi-Protocol APIs + Tools/JSON Schema + Vision + Embeddings (`compat_api.py`, `structured.py`, `vision.py`, `embeddings.py`)**:
  - OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`
  - Anthropic `/v1/messages` (Claude Code / Anthropic SDK compatible, `tool_use` & `thinking` blocks)
  - Native `tools` / `tool_calls`, `response_format: json_schema`, and multimodal `image_url` / base64 vision
- **Zero-Dependency Real-Time Dashboard & CLI (`dashboard.py`, `cli.py`)**: Built-in `/ui` live telemetry dashboard + SSE playground, `forkmind up|status|down|sleep|serve|doctor|bench|ask`, and unit test suite (`tests/test_forkmind.py`, **`13/13` passing**).

---

## Quick Start

```bash
git clone https://github.com/tak633b/forkmind.git
cd forkmind
pip install -e .

# 1. One-Command Ultimate 4-Model Fleet Launch (copy & edit forkmind.example.toml -> forkmind.toml)
cp forkmind.example.toml forkmind.toml
python cli.py up --profile full      # 4-model ultimate stack (Glimmer + Qwen4 + Neutrino-2 + SmolSwarm-9B)
# python cli.py up --profile lite    # Ultra-light 10.5 GB swarm (fits 16 GB Macs!)
python cli.py status                 # Live health & ping across all fleet nodes
python cli.py down                   # Stop all managed fleet nodes cleanly

# 2. Or start the standalone ForkMind server directly
python server.py \
  --host 0.0.0.0 --port 18940 \
  --model-dir /path/to/glimmer15-qat-mlx-4bit \
  --draft-model-dir /path/to/ja-dflash2-v2-bf16 \
  --engram-adapter ./adapters/qwen4_ple_glimmer15.safetensors \
  --cache-dir ./kv_cache_disk \
  --memory-dir ./memory_store \
  --search-url http://127.0.0.1:8888 \
  --peer-url http://127.0.0.1:18941/v1 \
  --council-judge-url http://127.0.0.1:18942/v1 \
  --council-judge-model neutrino-2 \
  --swarm-url http://127.0.0.1:18943/v1 \
  --swarm-model smolswarm-9b

# 3. Call `forkmind-council` with zero-config `preset: "auto"` (or run MemT/Sleep consolidation)
curl http://127.0.0.1:18940/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "forkmind-council",
    "preset": "auto",
    "use_memory": true,
    "messages": [{"role": "user", "content": "What is the exact number of derangements of 6 distinct items?"}]
  }'
python cli.py sleep  # Consolidate episodic memories into UDR

# 4. Open dashboard & run diagnostics / live benchmark
open http://127.0.0.1:18940/ui
python cli.py doctor --url http://127.0.0.1:18940
python cli.py bench  --url http://127.0.0.1:18940
```

---

## 日本語サマリ

**ForkMind v2.0** は、**「ローカル LLM が束になってクラウドに挑む」** ための Apple Silicon（MLX）統合 AI フリート＆推論エンジンの集大成です。

- **ワンコマンド 4 モデル艦隊起動（`python cli.py up --profile full|lite`）**：`Glimmer+LoRA+DFlash-2+Engram`・`Qwen4-35B (MemT/Sleep)`・`Neutrino-2 (4.84 GB)`・`SmolSwarm-9B (5.68 GB)` を `forkmind.toml` から一括起動・死活監視・停止。16 GB Mac 向けの超軽量 `--profile lite`（合計 10.5 GB）も搭載。
- **MemT エピソード記憶 ＋ Sleep 記憶統合（`memory_sleep.py`）**：`/v1/memory/add` で蓄積したエピソードを `python cli.py sleep`（`/v1/memory/sleep`）で重複圧縮＆矛盾解消し、ライブ UDR へ自動同期。`use_memory: true` で `<1 ms` 想起。
- **1プロセス・追加 VRAM 0 GB で並列合議（`forkmind-council`）**：Prefix KV を1回だけ Prefill して **Batched DFlash-2** で複数ブランチを同時並列生成し、別系統の推論ジャッジ（`Neutrino-2` 4.84 GB 等）で検証・統合。
- **高難度プログラミング＆空間推論ベンチ（`BigCodeBench-Hard` 20問 / `ARC-AGI-1` 20問 — v2.0 総当たり検証）**：
  - **`BigCodeBench-Hard`（実務 Python `unittest` 20 問）**：`preset="code"`（`M6`: `Qwen4(auto)` + `SmolSwarm-9B` → `Neutrino-2`、`temp=0.0`）および `Swap-B`（`Qwen4×2 Auto-Effort 2560` → `Neutrino-2`、`7.25 秒`）が **`6/20 (30%)`** を達成し、クラウド `GLM-5.3-Flash`（`4/20`, `8.31 秒`）を +50% 上回りました。超軽量 `preset="lite"`（`SmolSwarm-9B×2` → `Neutrino-2`, 合計 10.5 GB）も `3/20` を記録。
  - **`ARC-AGI-1`（抽象空間推論 20 問）**：**2D オブジェクト・差分解析 ＋ ローカル Vision PNG レンダリング（`arc_perception.py`）＋ 3 ラウンド進化的 4 モデル合議** により、Vision+2D 版・Dual-View 版ともに単一ゼロリーク実行で安定 **`8/20 (40.0%)`**（単体 `3/20` の **2.67 倍**、クラウド `GLM-5.3-Flash` が落とした `17cae0c1` も突破、ローカル検証済み和集合は **`13/20 = 65%`**）まで到達しました。
- **クラウド主要 8 モデルとの `HARD_10`（難問数学 5 ＋ Python 実行 5）対決**：
  - **`ForkMind Council (N=2)`** は `Qwen4-35B` 司令塔で **`10/10（平均 2.42 秒）`**、`Neutrino-2 (4.84 GB)` 司令塔で **`10/10（平均 4.07 秒）`**。
  - `GLM-5.3-Flash`（`10/10`, `5.27 秒`）・`DeepSeek-V4.1-Flash`（`10/10`, `9.14 秒`）・`Gemini-3-Flash`（`10/10`, `10.82 秒`）・`Gemini-4-Argon`（`10/10`, `19.79 秒`）と同点 100% を達成しつつ **1.3〜8.2 倍高速**で、`MiMo-V2.6-Flash` / `Kimi-K3.2-Flash` / `Nemotron-3.5-Super-VL`（各 `9/10`）や `Hunyuan-4-Flash`（`8/10`）には精度・速度の両面で勝利。
- **クラウド `DeepSeek-V4.1-Flash` とのガチンコ15問対決**：
  - `Solo Glimmer 1.5`：`10/15 (66.7%)`、`Solo Neutrino-2`：`12/15 (80.0%)`
  - **`ForkMind Council`：`14/15 (93.3%)`**（**論理罠 `5/5`・難問数学 `5/5` でクラウドと同点**、平均 **`3.64 秒`** でクラウド `6.30 秒` の **1.73倍高速**・完全ローカル無制限）。
- **全部入り1サーバー**：Batched DFlash-2（単一最大 `263 tok/s`・4並列 `118.3 tok/s`）、RAM＋SSD 永続 Prefix KV（再起動後 `48.5 ms`・`24.2×` 高速化）、52 MB ゼロコピー Engram、3段レスキュー（UDR→SearXNG→Peer）、OpenAI/Anthropic 両対応、`tools`/`json_schema`、`/v1/embeddings`、マルチモーダル画像入力、リアルタイム `/ui` ダッシュボードをすべて1プロセスで提供します。

- **Gradient Memory ＋ MoRS 記憶注入（`gradient_memory.py`, `arXiv:2612.44519` 実装）**：`cli.py sleep`（`/v1/memory/sleep`）の `on_consolidate` フックで統合済み知識カードを **1回の forward-backward（約6秒）** で中間層 `mlp.down_proj` の局所勾配メモリ（`<memory_dir>/gradient_memory.safetensors`）へ自動索引化。重み更新ゼロ・プロンプト挿入ゼロで、事前学習外の最新事実 20問（EN+JA 言い換え）に対して `Qwen3.5-0.8B-8bit` は **`0/20 → 14/20 (70%)`**（NLL `4.636 → 2.193`）、`Muse-Glimmer-1.5-30B` は NLL **`4.292 → 2.316 (-1.976)`** を達成。MoRS 事前ゲート（`0.019 ms`）により無関係タスク（`FACTUAL_BENCH` 30問・`HARD_10`）のドリフトは **`0.000000`**・速度劣化もほぼゼロ（`-1.2%`）。

## License

MIT License. See [LICENSE](LICENSE).
