"""The scripts must not depend on one person's home directory."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOME_PATH = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/")
OLD_BENCHES = ["bench_arc_and_bcb.py", "bench_bcb_cross_model.py", "bench_udr.py", "bench_v03.py"]


@pytest.mark.parametrize("path", sorted([*ROOT.glob("bench_*.py"), *(ROOT / "benchmarks").glob("*.py")]), ids=lambda p: p.name)
def test_no_home_directory_in_benchmarks(path):
    assert HOME_PATH.findall(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("name", OLD_BENCHES)
def test_old_benchmarks_resolve_the_repo_from_another_directory(name, tmp_path):
    """Run only the path set-up at the top of the script, from an unrelated working directory."""
    source = (ROOT / name).read_text(encoding="utf-8")
    head = source[: source.index("sys.path.insert(0, str(ROOT))")]
    code = f"ns = {{'__file__': {str(ROOT / name)!r}}}; exec({head!r}, ns); print(ns['ROOT'])"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert out.stdout.strip() == str(ROOT), out.stderr
