#!/usr/bin/env python3
"""Grade saved BigCodeBench-Hard answers again, without running any model.

    python benchmarks/grade_answers.py answers.jsonl            # official score only
    python benchmarks/grade_answers.py answers.jsonl --relaxed  # adds the relaxed column, for reference

Each line of the file is a JSON object with `task` ("BigCodeBench/15") and `text` (the model's reply).
This runs the saved code on this machine. Task 13 can contact a public FTP server; `--skip 13` leaves it out.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bcb_grading import eval_bcb_code  # noqa: E402
from bcb_relaxed import eval_relaxed, task_number  # noqa: E402
from bench_arc_bcb_council_vs_cloud import BCB_PATH, extract_python_code  # noqa: E402


def grade_answers(answers: list[dict], tasks: list[dict], relaxed: bool = False, jobs: int = 2) -> list[dict]:
    tests = {t["task_id"]: t["test"] for t in tasks}

    def one(ans: dict) -> dict:
        task_id = ans["task"]
        code = extract_python_code(ans.get("text") or "")
        official = eval_bcb_code(code, tests[task_id])
        row = {"task": task_id, "official": official[0], "detail": official[1]}
        if relaxed:
            row["relaxed"] = eval_relaxed(task_id, code, tests[task_id], official)[0]
        return row

    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(one, answers))


def format_table(rows: list[dict]) -> str:
    """The relaxed column appears only when it was asked for."""
    relaxed = bool(rows) and "relaxed" in rows[0]
    mark = {True: "PASS", False: "FAIL"}
    lines = ["task              official" + ("  relaxed (reference)" if relaxed else "")]
    for r in rows:
        lines.append(f"{r['task']:17s} {mark[r['official']]:8s}" + (f"  {mark[r['relaxed']]}" if relaxed else ""))
    lines.append(f"official: {sum(r['official'] for r in rows)}/{len(rows)}")
    if relaxed:
        lines.append(f"relaxed (reference, not comparable with published scores): {sum(r['relaxed'] for r in rows)}/{len(rows)}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--relaxed", action="store_true", help="Also show the relaxed column (see docs/bcb-relaxed-grading.md)")
    ap.add_argument("--skip", type=int, nargs="*", default=[], metavar="N", help="Task numbers to leave out")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    answers = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    answers = [a for a in answers if task_number(a["task"]) not in args.skip]
    tasks = json.loads(BCB_PATH.read_text(encoding="utf-8"))
    print(format_table(grade_answers(answers, tasks, args.relaxed, args.jobs)))


if __name__ == "__main__":
    main()
