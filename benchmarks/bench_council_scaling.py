#!/usr/bin/env python3
"""ForkMind Council Scaling Law Experiment: n_branches = 1 (Solo), 2, 3, 5, 8, 10
with Neutrino-2 (4.84 GB) Judge on 10 VERY HARD Competition Math + Tricky Coding Problems.
"""
import json
import re
import time
import urllib.request

URL = "http://127.0.0.1:18940/v1/chat/completions"

# All ground-truth answers verified programmatically in Python!
HARD_10 = [
    ("H1", "math", "How many integers n with 1 <= n <= 1000 are divisible by neither 2, nor 3, nor 5? Reply with ONLY the integer.", "exact_num", "266"),
    ("H2", "math", "What is the exact number of derangements of 7 distinct items (permutations with no fixed points)? Reply with ONLY the integer.", "exact_num", "1854"),
    ("H3", "math", "What is the remainder when 7^2025 is divided by 100? Reply with ONLY the integer.", "exact_num", "7"),
    ("H4", "math", "How many distinct positive integer solutions (x, y, z) with x >= 1, y >= 1, z >= 1 satisfy x + y + z = 12? Reply with ONLY the integer.", "exact_num", "55"),
    ("H5", "math", "In how many ways can you climb 10 stairs if at each step you can climb 1, 2, or 3 stairs (Tribonacci)? Reply with ONLY the integer.", "exact_num", "274"),
    (
        "H6", "code",
        "Write a Python function `longest_valid_parens(s: str) -> int` returning the length of the longest well-formed parentheses substring in `s`. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert longest_valid_parens('(()') == 2\nassert longest_valid_parens(')()())') == 4\nassert longest_valid_parens('()(())') == 6\nassert longest_valid_parens('((())(()))') == 10\nassert longest_valid_parens(')(') == 0\n",
    ),
    (
        "H7", "code",
        "Write a Python function `trap_rain_water(height: list[int]) -> int` computing how much water can be trapped after raining given an elevation map `height`. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert trap_rain_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_rain_water([4,2,0,3,2,5]) == 9\nassert trap_rain_water([]) == 0\nassert trap_rain_water([3,0,3]) == 3\n",
    ),
    (
        "H8", "code",
        "Write a Python function `max_subarray_circular(nums: list[int]) -> int` returning the maximum possible sum of a non-empty subarray of a circular integer array `nums` (note: handles all-negative arrays like [-3,-2,-5] -> -2!). Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert max_subarray_circular([1,-2,3,-2]) == 3\nassert max_subarray_circular([5,-3,5]) == 10\nassert max_subarray_circular([-3,-2,-5]) == -2\nassert max_subarray_circular([3,-1,2,-1]) == 4\n",
    ),
    (
        "H9", "code",
        "Write a Python function `min_window_subseq(s: str, t: str) -> str` returning the shortest contiguous substring of `s` that contains `t` as a subsequence (or '' if none; if tie, return the leftmost). Return ONLY a ```python ... ``` code block.",
        "py_test",
        "assert min_window_subseq('abcdebdde', 'bde') == 'bcde'\nassert min_window_subseq('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == ''\nassert min_window_subseq('cnhczmccqouqadqtmjjzl', 'mm') == 'mccqouqadqtm'\n",
    ),
    (
        "H10", "code",
        "Write a Python function `num_islands(grid: list[list[str]]) -> int` counting 4-directionally connected '1' islands without mutating the caller's `grid`. Return ONLY a ```python ... ``` code block.",
        "py_test",
        "g = [['1','1','0','0'],['1','1','0','0'],['0','0','1','0'],['0','0','0','1']]\ng_orig = [r[:] for r in g]\nassert num_islands(g) == 3\nassert g == g_orig\nassert num_islands([]) == 0\n",
    ),
]


def post(payload):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        obj = json.loads(r.read().decode())
    return time.perf_counter() - t0, (obj["choices"][0]["message"].get("content") or "").strip(), obj.get("forkmind_meta", {})


def grade(kind, exp, ans):
    if kind == "exact_num":
        nums = re.findall(r"-?\d+", ans.replace(",", ""))
        return bool(nums) and (nums[-1] == exp or (len(nums) == 1 and nums[0] == exp))
    m = re.search(r"```python\s*(.*?)```", ans, flags=re.S)
    code = m.group(1) if m else ans
    code = re.sub(r"^```[a-z]*\s*|\s*```$", "", code.strip(), flags=re.S)
    ns = {}
    try:
        exec(code + "\n" + exp, ns, ns)
        return True
    except Exception:
        return False


def main():
    summary = []
    for n in (1, 2, 3, 5, 8, 10):
        ok_m = ok_c = 0
        s1_sum = s2_sum = tot_sum = 0.0
        print(f"\n=== n_branches = {n} {'(Solo Glimmer)' if n == 1 else '(Council + Neutrino-2)'} ===", flush=True)
        for tid, cat, q, kind, exp in HARD_10:
            if n == 1:
                payload = {"model": "forkmind-fast", "messages": [{"role": "user", "content": q}], "max_tokens": 384, "temperature": 0.0}
            else:
                payload = {"model": "forkmind-council", "n_branches": n, "messages": [{"role": "user", "content": q}], "max_tokens": 384, "temperature": 0.0}
            try:
                dt, ans, meta = post(payload)
                ok = grade(kind, exp, ans)
            except Exception as e:
                dt, ans, meta, ok = 0.0, f"ERR:{e}", {}, False
            if cat == "math":
                ok_m += int(ok)
            else:
                ok_c += int(ok)
            tot_sum += dt
            s1_sum += float(meta.get("stage1_sec", dt))
            s2_sum += float(meta.get("stage2_sec", 0.0))
            print(f"  [{tid}/{cat}] {'PASS' if ok else 'FAIL'} | {dt:5.2f}s (s1={meta.get('stage1_sec', dt):.2f}s s2={meta.get('stage2_sec', 0.0):.2f}s)", flush=True)
        tot = ok_m + ok_c
        row = (n, tot, ok_m, ok_c, tot_sum / 10, s1_sum / 10, s2_sum / 10)
        summary.append(row)
        print(f"-> N={n:2d}: {tot}/10 (math={ok_m}/5, code={ok_c}/5) | avg={tot_sum/10:.2f}s (stage1={s1_sum/10:.2f}s, judge={s2_sum/10:.2f}s)", flush=True)

    print("\n=== SCALING SUMMARY ===", flush=True)
    for n, tot, om, oc, avg, s1, s2 in summary:
        print(f"  N={n:2d} | Score={tot:2d}/10 (math {om}/5, code {oc}/5) | avg={avg:5.2f}s | stage1_batch={s1:5.2f}s | judge={s2:5.2f}s", flush=True)


if __name__ == "__main__":
    main()
