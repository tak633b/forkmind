"""Tests for the BigCodeBench-Hard download script (no network)."""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import fetch_bcb_hard_20 as fetch


def _rows():
    return [{**{f: f"{f}-{i}" for f in fetch.FIELDS}, "task_id": f"BigCodeBench/{i}", "question": "x"} for i in reversed(fetch.TASK_IDS)]


def test_select_keeps_order_and_only_needed_fields():
    tasks = fetch.select(_rows())
    assert [t["task_id"] for t in tasks] == [f"BigCodeBench/{i}" for i in fetch.TASK_IDS]
    assert set(tasks[0]) == set(fetch.FIELDS)
    with pytest.raises(SystemExit):
        fetch.select(_rows()[1:])


def test_changed_contents_are_rejected(monkeypatch):
    tasks = fetch.select(_rows())
    monkeypatch.setattr(fetch, "SHA256", fetch.digest(tasks))
    fetch.verify(tasks)
    tasks[3]["test"] += " "
    with pytest.raises(SystemExit):
        fetch.verify(tasks)


def test_existing_file_is_checked_and_never_overwritten(tmp_path, monkeypatch, capsys):
    out = tmp_path / "bcb.json"
    out.write_text(json.dumps(fetch.select(_rows())))
    before = out.read_bytes()
    monkeypatch.setattr(fetch, "fetch", lambda: pytest.fail("must not download"))
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(out)])
    with pytest.raises(SystemExit):
        fetch.main()
    monkeypatch.setattr(fetch, "SHA256", fetch.digest(json.loads(before)))
    fetch.main()
    assert "contents OK" in capsys.readouterr().out and out.read_bytes() == before


def test_check_skips_the_network_task_and_counts_failures(capsys):
    suite = "import unittest\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(f(), 1)\n"
    row = lambda i, v: {"task_id": f"BigCodeBench/{i}", "complete_prompt": "def f():\n", "canonical_solution": f"    return {v}\n", "test": suite}
    assert fetch.check([row(13, 0), row(15, 1), row(17, 0)]) == 1
    assert "1/2 passed (task 13 skipped)" in capsys.readouterr().out


def test_bench_extra_covers_every_module():
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["bench"]
    for package in fetch.MODULES.values():
        assert any(line.startswith(package) for line in extra), package
