#!/usr/bin/env python3
"""Head-to-Head 15-Task Hard Multi-Axis Benchmark:
  1. Solo Glimmer 1.5-30B (local :18940)
  2. Solo Neutrino-2 4.8GB (local :18942)
  3. ForkMind Council (Glimmer x3 Batched DFlash-2 + Neutrino-2 Judge, local :18940)
  4. Cloud OpenCode `opencode/deepseek-v4.1-flash-free`

Categories (15 tasks total, 100% deterministic grading):
  - Logic & Cognitive Traps (5)
  - Hard Math & Combinatorics (5)
  - Hard Python Coding & Bugfix (5, verified by live Python unit tests!)
"""
import json
import re
import subprocess
import time
import urllib.request

FORKMIND_URL = "http://127.0.0.1:18940/v1/chat/completions"
NEUTRINO_URL = "http://127.0.0.1:18942/v1/chat/completions"

TASKS = [
    # --- 1. Logic & Cognitive Traps (5) ---
    ("L1", "logic", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Reply with ONLY the integer.", "exact_num", "5"),
    ("L2", "logic", "A snail climbs 3 meters up a 10-meter well each day, and slides down 2 meters each night. On which day does the snail first reach the top (10 meters)? Reply with ONLY the integer.", "exact_num", "8"),
    ("L3", "logic", "Alice has 3 brothers. Each of Alice's brothers has 2 sisters. Assuming all siblings share the same two parents, how many girls (including Alice) are in this family? Reply with ONLY the integer.", "exact_num", "2"),
    ("L4", "logic", "You have 12 identical-looking coins, one of which is counterfeit (either heavier or lighter than the rest). What is the minimum number of weighings on a balance scale required to guarantee identifying the counterfeit coin AND whether it is heavier or lighter? Reply with ONLY the integer.", "exact_num", "3"),
    ("L5", "logic", "In a tournament with 37 players, it is single-elimination (every match eliminates 1 player, no ties). How many total matches must be played to determine the single champion? Reply with ONLY the integer.", "exact_num", "36"),

    # --- 2. Hard Math & Combinatorics (5) ---
    ("M1", "math", "What is the exact number of derangements of 6 distinct items (permutations with no fixed points)? Reply with ONLY the integer.", "exact_num", "265"),
    ("M2", "math", "What is the remainder when 3^100 is divided by 13? Reply with ONLY the integer.", "exact_num", "3"),
    ("M3", "math", "How many trailing zeros are in 100! (100 factorial)? Reply with ONLY the integer.", "exact_num", "24"),
    ("M4", "math", "Compute the sum of all integers from 1 to 200 (inclusive) that are divisible by 3 or 7. Reply with ONLY the integer.", "exact_num", "8530"),
    ("M5", "math", "How many distinct positive divisors does 360 have? Reply with ONLY the integer.", "exact_num", "24"),

    # --- 3. Hard Python Coding & Bugfix (5, executable unit tests) ---
    (
        "C1", "code",
        "Write a Python function `longest_valid_parens(s: str) -> int` that returns the length of the longest valid (well-formed) parentheses substring in `s` (e.g. '(()' -> 2, ')()())' -> 4, '()(())' -> 6). Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert longest_valid_parens('(()') == 2\nassert longest_valid_parens(')()())') == 4\nassert longest_valid_parens('') == 0\nassert longest_valid_parens('()(())') == 6\nassert longest_valid_parens('((())(()))') == 10\n",
    ),
    (
        "C2", "code",
        "Write a Python function `min_edit_distance(a: str, b: str) -> int` that computes the exact Levenshtein edit distance (insert, delete, replace each cost 1) between strings `a` and `b`. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert min_edit_distance('kitten', 'sitting') == 3\nassert min_edit_distance('', 'abc') == 3\nassert min_edit_distance('intention', 'execution') == 5\nassert min_edit_distance('abc', 'abc') == 0\n",
    ),
    (
        "C3", "code",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or touching intervals (e.g. [[1,3],[3,5]] -> [[1,5]]) and returns them sorted by start. Must handle empty input without mutating caller's list. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\nassert merge_intervals([[5,6],[1,2],[2,5]]) == [[1,6]]\n",
    ),
    (
        "C4", "code",
        "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation with '+', '-', '*', '/' where integer division truncates toward zero (e.g. int(-6 / 4) == -1, NOT floor division!). Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\nassert eval_rpn(['-6','4','/']) == -1\n",
    ),
    (
        "C5", "code",
        "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed, duplicates count, e.g. [3,2,3,1,2,4,5,5,6], k=4 -> 4). Must work for negative numbers and single-element lists. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\nassert kth_largest([-1,-5,-2], 2) == -2\nassert kth_largest([42], 1) == 42\n",
    ),
]


def post_openai(url: str, payload: dict) -> tuple[float, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        obj = json.loads(r.read().decode("utf-8"))
    return time.perf_counter() - t0, (obj["choices"][0]["message"].get("content") or "").strip()


def run_opencode(model: str, prompt: str) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(
        ["opencode", "run", "-m", model, prompt],
        capture_output=True,
        text=True,
        timeout=120,
    )
    dt = time.perf_counter() - t0
    out = (p.stdout or "").strip()
    # Strip ANSI escape codes if any
    out = re.sub(r"\x1b\[[0-9;]*m", "", out).strip()
    return dt, out


def grade(kind: str, expected: str, ans: str) -> bool:
    if kind == "exact_num":
        nums = re.findall(r"-?\d+", ans.replace(",", ""))
        if not nums:
            return False
        # Accept if final number or sole number matches expected
        return nums[-1] == expected or (len(nums) == 1 and nums[0] == expected)
    if kind == "py_test":
        m = re.search(r"```python\s*(.*?)```", ans, flags=re.S)
        code = m.group(1) if m else ans
        code = re.sub(r"^```[a-z]*\s*|\s*```$", "", code.strip(), flags=re.S)
        ns = {}
        try:
            exec(code + "\n" + expected, ns, ns)
            return True
        except Exception:
            return False
    return False


def eval_arm(name: str, fn):
    cats = {"logic": [0, 0], "math": [0, 0], "code": [0, 0]}
    tot_dt = 0.0
    print(f"\n==================== {name} ====================", flush=True)
    for tid, cat, prompt, kind, exp in TASKS:
        try:
            dt, ans = fn(prompt)
            ok = grade(kind, exp, ans)
        except Exception as e:
            dt, ans, ok = 0.0, f"ERR:{e}", False
        cats[cat][1] += 1
        cats[cat][0] += int(ok)
        tot_dt += dt
        preview = ans.replace("\n", " ")[:55]
        print(f"  [{tid}/{cat:5s}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s | {preview}", flush=True)
    tot_ok = sum(v[0] for v in cats.values())
    tot_n = sum(v[1] for v in cats.values())
    print(
        f"-> {name}: {tot_ok}/{tot_n} ({tot_ok/tot_n*100:.1f}%) "
        f"[logic={cats['logic'][0]}/5, math={cats['math'][0]}/5, code={cats['code'][0]}/5] "
        f"| avg={tot_dt/tot_n:.2f}s/q",
        flush=True,
    )
    return tot_ok, cats, tot_dt / tot_n


if __name__ == "__main__":
    eval_arm(
        "1. Solo Glimmer 1.5-30B (Local)",
        lambda q: post_openai(FORKMIND_URL, {"model": "forkmind-fast", "messages": [{"role": "user", "content": q}], "max_tokens": 384, "temperature": 0.0}),
    )
    eval_arm(
        "2. Solo Neutrino-2 4.8GB (Local)",
        lambda q: post_openai(NEUTRINO_URL, {"model": "neutrino-2", "messages": [{"role": "user", "content": q}], "max_tokens": 512, "temperature": 0.0}),
    )
    eval_arm(
        "3. ForkMind Council (Glimmer x3 + Neutrino-2 Judge, Local)",
        lambda q: post_openai(FORKMIND_URL, {"model": "forkmind-council", "messages": [{"role": "user", "content": q}], "max_tokens": 512, "temperature": 0.0}),
    )
    eval_arm(
        "4. Cloud OpenCode DS4.1-Flash-Free",
        lambda q: run_opencode("opencode/deepseek-v4.1-flash-free", q),
    )
