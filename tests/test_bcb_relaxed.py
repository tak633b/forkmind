"""Tests for the relaxed (reference) grading. Tests that need the downloaded tasks are skipped without them."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import bench_arc_bcb_council_vs_cloud as bench
import grade_answers
from bcb_grading import eval_bcb_code
from bcb_relaxed import RELAXATIONS, eval_relaxed, relax_test, task_number
from fetch_bcb_hard_20 import missing_packages

SUITE_15 = (
    "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n"
    '        self.assertIn("Error executing command", task_func())\n'
)
ANSWER_15 = "```python\ndef task_func():\n    return 'exit code 1'\n```"
ROW_15 = {"task_id": "BigCodeBench/15", "instruct_prompt": "q", "test": SUITE_15}

needs_tasks = pytest.mark.skipif(not bench.BCB_PATH.is_file(), reason="run benchmarks/fetch_bcb_hard_20.py first")
needs_packages = pytest.mark.skipif(bool(missing_packages()), reason='pip install -e ".[bench]"')


def _tasks():
    return {task_number(t["task_id"]): t for t in json.loads(bench.BCB_PATH.read_text(encoding="utf-8"))}


def test_official_pass_is_kept_and_other_tasks_are_untouched():
    assert eval_relaxed("BigCodeBench/15", "", "", (True, "OK")) == (True, "OK")
    assert relax_test("BigCodeBench/19", "x") is None
    assert eval_relaxed("BigCodeBench/19", "", "x", (False, "why")) == (False, "why")


def test_changed_official_test_is_an_error():
    with pytest.raises(ValueError):
        relax_test("BigCodeBench/15", "something else")


def test_saved_answers_show_the_relaxed_column_only_on_request():
    answers = [{"task": "BigCodeBench/15", "text": ANSWER_15}]
    default = grade_answers.grade_answers(answers, [ROW_15])
    assert default == [{"task": "BigCodeBench/15", "official": False, "detail": "FAILED (failures=1)"}]
    assert "relaxed" not in grade_answers.format_table(default)
    both = grade_answers.grade_answers(answers, [ROW_15], relaxed=True)
    assert (both[0]["official"], both[0]["relaxed"]) == (False, True)
    table = grade_answers.format_table(both)
    assert "official: 0/1" in table and "reference" in table


def test_benchmark_reports_the_official_score_by_default(capsys):
    fn = lambda prompt: (1.0, ANSWER_15)
    default = bench.run_bcb_arm("arm", fn, [ROW_15])
    assert default == {"arm": "arm", "bcb_hits": 0, "bcb_avg_sec": 1.0, "bcb_max_sec": 1.0}
    assert "relaxed" not in capsys.readouterr().out
    assert bench.run_bcb_arm("arm", fn, [ROW_15], relaxed=True) == {**default, "bcb_relaxed_hits": 1}


def test_every_relaxation_is_documented():
    doc = (ROOT / "docs" / "bcb-relaxed-grading.md").read_text(encoding="utf-8")
    assert [n for n in RELAXATIONS if f"\n| {n} |" not in doc] == []


@needs_tasks
@needs_packages
def test_reference_solutions_pass_and_stubs_fail():
    tasks = _tasks()

    def run(job):
        n, stub = job
        t = tasks[n]
        body = "    return None\n" if stub else t["canonical_solution"]
        return n, stub, eval_bcb_code(t["complete_prompt"] + body, relax_test(t["task_id"], t["test"]))

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(run, [(n, stub) for n in RELAXATIONS for stub in (False, True)]))
    wrong = [(n, "stub" if stub else "reference", err) for n, stub, (ok, err) in results if ok == stub]
    assert wrong == []
