"""Tests for the BigCodeBench grader (no GPU, no network, no model)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import bcb_grading
from bcb_grading import eval_bcb_code, grading_timeout

SUITE = """
import unittest
class TestCases(unittest.TestCase):
    def test_value(self):
        self.assertEqual(task_func(), 1)
"""


def test_pass_fail_and_empty():
    assert eval_bcb_code("def task_func():\n    return 1", SUITE) == (True, "OK")
    ok, err = eval_bcb_code("def task_func():\n    return 2", SUITE)
    assert not ok and "failures=1" in err
    assert eval_bcb_code("  \n", SUITE) == (False, "EmptyCode")


def test_default_limit_leaves_room_for_the_slowest_reference(monkeypatch):
    # The reference solution of BigCodeBench/17 needs about 15 s.
    monkeypatch.delenv(bcb_grading.TIMEOUT_ENV, raising=False)
    assert grading_timeout() >= 30


def test_limit_can_be_overridden(monkeypatch):
    slow = "import time\ndef task_func():\n    time.sleep(2)\n    return 1"
    monkeypatch.setenv(bcb_grading.TIMEOUT_ENV, "0.5")
    assert eval_bcb_code(slow, SUITE) == (False, "TimeoutError")
    assert eval_bcb_code(slow, SUITE, timeout_sec=20) == (True, "OK")
    monkeypatch.setenv(bcb_grading.TIMEOUT_ENV, "0")
    with pytest.raises(ValueError):
        grading_timeout()


def test_timeout_also_stops_grandchildren(tmp_path):
    pid_file = tmp_path / "pid"
    code = (
        "import subprocess\n"
        "def task_func():\n"
        "    p = subprocess.Popen(['sleep', '30'])\n"
        f"    open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "    p.wait()\n"
        "    return 1"
    )
    t0 = time.perf_counter()
    assert eval_bcb_code(code, SUITE, timeout_sec=2) == (False, "TimeoutError")
    assert time.perf_counter() - t0 < 10
    pid = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail("the grandchild outlived the timeout")


def test_answers_do_not_write_into_the_caller_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = "def task_func():\n    open('leftover.txt', 'w').write('x')\n    return 1"
    assert eval_bcb_code(code, SUITE) == (True, "OK")
    assert list(tmp_path.iterdir()) == []


def test_benchmark_scripts_share_one_grader():
    import bench_arc_bcb_council_vs_cloud as bench

    assert bench.eval_bcb_code is eval_bcb_code
    copies = [p.name for p in [*ROOT.glob("*.py"), *(ROOT / "benchmarks").glob("*.py")] if "def eval_bcb_code" in p.read_text(encoding="utf-8")]
    assert copies == ["bcb_grading.py"]
