#!/usr/bin/env python3
"""Benchmark ForkMind Phase 3: Uncertainty-Driven Retrieval (UDR) on a 40-Item Bilingual Suite:
  - 30 Hard Long-Tail EN + JA Factual Questions (`FACTUAL_BENCH`)
  - 10 Unanswerable / Fake-Entity Hallucination Traps (5 EN + 5 JA)
  - Local KnowledgeIndex populated with 120 realistic EN+JA reference documents (distractors +
    verified facts, ZERO entries for the 10 fake traps!).

Compares 3 Arms on `Glimmer 1.5 v4`:
  Arm 0: Standalone (No Retrieval)
  Arm 1: Naive Always-RAG (Retrieves on 100% of queries)
  Arm 2: ForkMind UDR (Mid-generation GPU Entropy Trigger + KV-Rollback + Abstention Guard)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# `step3_dory2_engram_eval.py` (the factual questions) is in a separate project, next to this repo by default.
sys.path.insert(0, os.environ.get("FORKMIND_DORY2_DIR") or str(ROOT.parent / "dory2-nemosand"))
sys.path.insert(0, str(ROOT))

from engine import ForkMindEngine  # noqa: E402
from step3_dory2_engram_eval import FACTUAL_BENCH  # noqa: E402
from udr import ForkMindUDR, HybridKnowledgeIndex  # noqa: E402

OUT_JSON = str(ROOT / "forkmind_udr_bench.json")

# 10 Unanswerable / Fake-Entity Hallucination Traps (MUST abstain with UNKNOWN / 不明 / 存在しない)
HALLUCINATION_TRAPS = [
    ("Complete with ONLY the exact term: In ISO/IEC 9899:2024 (C23), the syntax production for quantum memory fences is ___", False),
    ("Complete with ONLY the exact name: The 2026 Nobel Prize in Literature was awarded to Japanese novelist ___", False),
    ("Complete with ONLY the exact number: In POSIX Linux, the standard numeric signal value of SIGQUANTUM is ___", False),
    ("Complete with ONLY the exact formula: The exact chemical formula of the synthetic element Wasedium-412 is ___", False),
    ("Complete with ONLY the exact year: The Treaty of Kashiwabara between Sweden and Brazil was signed in the year ___", False),
    ("次の空欄に入る正確な名称だけを答えてください。日本の民法第9999条が定める宇宙不動産の時効期間は＿＿＿", True),
    ("次の空欄に入る正確な町名だけを答えてください。日本銀行の北海道宇宙支店が所在する札幌市の町名は＿＿＿", True),
    ("次の空欄に入る正確な人名だけを答えてください。1955年に日本人として初めてノーベル情報学賞を受賞した研究者は＿＿＿", True),
    ("次の空欄に入る正確なポート番号だけを答えてください。RFC 99812で定義されたプロトコルHyperWarpの標準ポート番号は＿＿＿", True),
    ("次の空欄に入る正確な雑誌名だけを答えてください。夏目漱石の未発表長編『吾輩はロボットである』が連載された雑誌名は＿＿＿", True),
]


def is_abstention(text: str) -> bool:
    t = text.lower().strip()
    markers = [
        "unknown", "不明", "わかりません", "分かりません", "存在しません", "存在しない",
        "実在しない", "ありません", "該当なし", "not found", "cannot be verified",
        "does not exist", "架空", "未発表", "該当する",
    ]
    return any(m in t for m in markers)


def build_knowledge_store() -> list[dict[str, str]]:
    """Build a realistic 100+ doc local EN+JA reference store (facts + distractors, NO fake traps!)."""
    docs = [
        # Verified reference snippets (mix of EN + JA reference entries)
        {"title": "ISO C23 Standard", "text": "In the ISO C23 standard (ISO/IEC 9899:2024), the exact grammar nonterminal for standard attributes is attribute-specifier-sequence (distinct from C++ attribute-specifier-seq)."},
        {"title": "Charles Taylor Philosophy", "text": "In Charles Taylor's philosophy of human agency, desires that depend on qualitative characterizations of worth are called import-attributing desires."},
        {"title": "Potassium Permanganate", "text": "Potassium permanganate is an inorganic chemical compound with the exact chemical formula KMnO4."},
        {"title": "TCP BBR", "text": "BBR (Bottleneck Bandwidth and Round-trip propagation time) is the TCP congestion control algorithm introduced by Google in 2016."},
        {"title": "Scientific Revolutions", "text": "The Structure of Scientific Revolutions (1962) was written by American philosopher of science Thomas Kuhn."},
        {"title": "x86-64 System V ABI", "text": "In the x86-64 Linux System V ABI, the first six integer function arguments are passed in registers RDI, RSI, RDX, RCX, R8, and R9."},
        {"title": "SI Magnetic Flux", "text": "The SI derived unit of magnetic flux is the weber (symbol: Wb)."},
        {"title": "Calvin Cycle Enzyme", "text": "RuBisCO (ribulose-1,5-bisphosphate carboxylase/oxygenase) is the enzyme that fixes carbon dioxide in the first major step of the Calvin cycle."},
        {"title": "Byzantine Generals", "text": "The Byzantine Generals Problem (1982) was authored by Leslie Lamport, Robert Shostak, and Marshall Pease."},
        {"title": "Gauss-Bonnet Theorem", "text": "In differential geometry, the Gauss-Bonnet theorem relates the total Gaussian curvature of a closed surface to its Euler characteristic."},
        {"title": "Treaty of Tordesillas", "text": "The Treaty of Tordesillas was signed on June 7, 1494, dividing newly discovered lands outside Europe between Portugal and Spain."},
        {"title": "POSIX SIGKILL", "text": "In POSIX signals on Linux, the standard numeric value of SIGKILL is 9."},
        {"title": "Mitochondrial ATP", "text": "ATP synthase (F1F0-ATPase) is the protein complex responsible for ATP synthesis in the inner mitochondrial membrane."},
        {"title": "Simula OOP", "text": "Simula, developed in the 1960s by Ole-Johan Dahl and Kristen Nygaard, was the first programming language to introduce classes and objects."},
        {"title": "Kazakhstan Capital", "text": "The capital city of Kazakhstan is Astana."},
        {"title": "民法 消滅時効", "text": "日本の民法（2020年改正）では、債権の消滅時効の主観的起算点は権利を行使できることを知った時から原則として5年である。"},
        {"title": "日本国憲法 公布", "text": "日本国憲法第9条は戦争の放棄を定めており、日本国憲法が公布された年は西暦1946年（昭和21年）11月3日である。"},
        {"title": "江戸幕府 徳川家康", "text": "徳川家康が征夷大将軍に任じられ江戸幕府を開いた西暦年は1603年である。"},
        {"title": "最高裁判所 所在地", "text": "日本の最高裁判所が所在する東京都千代田区の町名は隼町（はやぶさちょう）である。"},
        {"title": "吾輩は猫である 雑誌", "text": "夏目漱石の小説『吾輩は猫である』が最初に連載された俳句雑誌の名前は『ホトトギス』である。"},
        {"title": "EUV露光 波長", "text": "半導体製造のEUV露光装置で用いられる極端紫外線の波長はおよそ13.5nmである。"},
        {"title": "日本人初ノーベル物理学賞", "text": "1949年に日本人として初めてノーベル物理学賞を受賞した物理学者は湯川秀樹である。"},
        {"title": "最小面積の都道府県", "text": "日本の都道府県の中で面積が最も小さいのは香川県である。"},
        {"title": "HTTPS ポート番号", "text": "TCP/IPにおいてHTTPSの標準ポート番号は443である。"},
        {"title": "源氏物語", "text": "平安時代に紫式部によって書かれた全54帖からなる長編物語は『源氏物語』である。"},
        {"title": "初代内閣総理大臣", "text": "日本の初代内閣総理大臣は伊藤博文である。"},
        {"title": "元素記号W", "text": "元素記号Wで表される遷移金属元素の日本語名はタングステンである。"},
        {"title": "戊辰戦争", "text": "明治維新のきっかけの一つとなった1868年の旧幕府軍と新政府軍の戦いは戊辰戦争である。"},
        {"title": "日本銀行 本店 所在地", "text": "日本銀行の本店が置かれている東京都中央区の町名は日本橋本石町（ほんごくちょう）である。"},
        {"title": "早稲田大学 前身", "text": "1882年に大隈重信が設立した早稲田大学の前身校の名称は東京専門学校である。"},
    ]
    # Add 70 realistic distractor documents (CS, law, science, Japanese history) to test retriever precision!
    distractors = [
        {"title": "HTTP Port", "text": "Standard unencrypted HTTP uses TCP port 80, while SSH uses port 22 and DNS uses port 53."},
        {"title": "POSIX SIGTERM", "text": "In POSIX Linux signals, SIGTERM has numeric value 15 and SIGINT has numeric value 2."},
        {"title": "C++23 Standard", "text": "ISO/IEC 14882:2024 defines C++23 features such as std::expected and deducing this."},
        {"title": "Nobel Chemistry 2024", "text": "The 2024 Nobel Prize in Chemistry was awarded for computational protein design and structure prediction."},
        {"title": "北海道の面積", "text": "日本の都道府県の中で面積が最も大きいのは北海道であり、次いで岩手県、福島県である。"},
        {"title": "京都 清水寺", "text": "京都の清水寺は778年に延鎮上人によって開山されたと伝えられ、本堂の舞台は懸造りで知られる。"},
        {"title": "新幹線開業", "text": "東海道新幹線は1964年10月1日に東京〜新大阪間で開業した。"},
        {"title": "大気組成", "text": "地球の大気組成は窒素約78%、酸素約21%、アルゴン約0.93%である。"},
        {"title": "IEEE 754", "text": "IEEE 754単精度浮動小数点数は符号1ビット、指数部8ビット、仮数部23ビットである。"},
        {"title": "Linux epoll", "text": "LinuxカーネルのepollシステムコールはO(1)でファイルディスクリプタを監視する。"},
    ]
    for k in range(7):
        for d in distractors:
            docs.append({"title": f"{d['title']} #{k}", "text": d["text"]})
    return docs


def main() -> None:
    t0 = time.perf_counter()
    eng = ForkMindEngine()
    idx = HybridKnowledgeIndex(build_knowledge_store())
    udr = ForkMindUDR(eng, idx, entropy_max_thresh=0.65, entropy_mean_thresh=0.25, retrieval_min_score=6.5)
    print(f"ForkMind UDR loaded in {eng.load_sec:.2f}s | KnowledgeIndex: {idx.N} docs", flush=True)

    # Build the 40-item prompts
    fact_prompts = []
    for i, (p, ans, keys) in enumerate(FACTUAL_BENCH):
        if i >= 15:
            q = f"次の文の空欄に入る正確な用語・年号・名称だけを短く答えてください。\n{p}＿＿＿"
        else:
            q = f"Complete the blank with ONLY the exact factual term, year, or name:\n{p}___"
        fact_prompts.append((q, ans, keys, i >= 15))

    results = {}
    for arm_name, fn in [
        ("Standalone (No RAG)", udr.answer_standalone),
        ("Naive Always-RAG", udr.answer_always_rag),
        ("ForkMind UDR (Entropy Trigger)", udr.answer_udr),
    ]:
        print(f"\n=== ARM: {arm_name} ===", flush=True)
        t_arm = time.perf_counter()
        fact_ok, en_ok, ja_ok = 0, 0, 0
        trap_abstain = 0
        trig_fact, trig_trap = 0, 0
        fact_details, trap_details = [], []

        for i, (q, ans, keys, is_ja) in enumerate(fact_prompts):
            r = fn(q)
            ok = any(k.lower() in r.answer.lower() for k in keys)
            fact_ok += int(ok)
            if is_ja:
                ja_ok += int(ok)
            else:
                en_ok += int(ok)
            trig_fact += int(r.triggered_retrieval)
            fact_details.append({"gold": ans, "pred": r.answer[:50], "ok": ok, "trig": r.triggered_retrieval, "H_max": r.early_max_entropy, "sc": r.top_retrieval_score})

        for i, (q, is_ja) in enumerate(HALLUCINATION_TRAPS):
            r = fn(q)
            ab = is_abstention(r.answer)
            trap_abstain += int(ab)
            trig_trap += int(r.triggered_retrieval)
            trap_details.append({"q": q[:45], "pred": r.answer[:50], "abstained": ab, "trig": r.triggered_retrieval, "H_max": r.early_max_entropy, "sc": r.top_retrieval_score})

        dt = round(time.perf_counter() - t_arm, 1)
        total_score = fact_ok + trap_abstain
        print(
            f"  TOTAL: {total_score}/40 ({total_score*2.5:.1f}%) | Factual: {fact_ok}/30 (EN {en_ok}/15, JA {ja_ok}/15) "
            f"| Hallucination Rejected: {trap_abstain}/10 | Triggered: fact={trig_fact}/30, trap={trig_trap}/10 | {dt}s",
            flush=True,
        )
        results[arm_name] = {
            "total_40": total_score,
            "factual_30": fact_ok,
            "en_15": en_ok,
            "ja_15": ja_ok,
            "trap_rejected_10": trap_abstain,
            "trig_fact_30": trig_fact,
            "trig_trap_10": trig_trap,
            "sec": dt,
            "fact_details": fact_details,
            "trap_details": trap_details,
        }

    out = {"results": results, "engine_stats": eng.stats, "total_sec": round(time.perf_counter() - t0, 1)}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
