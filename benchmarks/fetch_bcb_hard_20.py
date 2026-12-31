#!/usr/bin/env python3
"""Download the 20 BigCodeBench-Hard tasks used in this repo, and check them.

    python benchmarks/fetch_bcb_hard_20.py           # download to benchmarks/bcb_hard_20.json
    python benchmarks/fetch_bcb_hard_20.py --check   # run every reference solution through the grader

The tasks are not bundled: the card of `bigcode/bigcodebench-hard` states no license (its parent dataset,
`bigcode/bigcodebench`, is Apache-2.0). `--check` runs code from that dataset on this machine.
Task 13 can contact a public FTP test server, so `--check` skips it unless `--network` is given.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bcb_grading import eval_bcb_code  # noqa: E402

OUT = Path(__file__).resolve().parent / "bcb_hard_20.json"
SPLIT = "v0.1.4"
TASK_IDS = [13, 15, 17, 19, 120, 123, 129, 147, 161, 211, 273, 274, 287, 308, 310, 313, 324, 326, 346, 368]
FIELDS = ("task_id", "complete_prompt", "instruct_prompt", "canonical_solution", "test", "entry_point", "libs")
SHA256 = "329dd55fe9eec90b18ecf47752bf638a6d9a56cd624bfcadc3387b1dcda3dc09"
URL = (
    "https://datasets-server.huggingface.co/rows?dataset=bigcode%2Fbigcodebench-hard"
    f"&config=default&split={SPLIT}&offset=0&length=60"
)
# Import name -> package name. `pip install -e ".[bench]"` installs all of them.
MODULES = {"bs4": "beautifulsoup4", "cgi": "legacy-cgi", "faker": "faker", "pandas": "pandas", "psutil": "psutil", "requests": "requests"}


def digest(tasks: list[dict]) -> str:
    """SHA-256 of the fields the benchmarks use, in a fixed order, so the file layout does not matter."""
    rows = [[t[f] for f in FIELDS] for t in tasks]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def select(rows: list[dict]) -> list[dict]:
    by_id = {r["task_id"]: r for r in rows}
    missing = [i for i in TASK_IDS if f"BigCodeBench/{i}" not in by_id]
    if missing:
        raise SystemExit(f"tasks missing from the download: {missing}")
    return [{f: by_id[f"BigCodeBench/{i}"][f] for f in FIELDS} for i in TASK_IDS]


def verify(tasks: list[dict]) -> None:
    got = digest(tasks)
    if got != SHA256:
        raise SystemExit(f"task contents differ from the measured ones (sha256 {got}, expected {SHA256})")


def fetch() -> list[dict]:
    with urllib.request.urlopen(URL, timeout=60) as resp:
        tasks = select([r["row"] for r in json.load(resp)["rows"]])
    verify(tasks)
    return tasks


def missing_packages() -> list[str]:
    return [pkg for mod, pkg in MODULES.items() if importlib.util.find_spec(mod) is None]


def check(tasks: list[dict], network: bool = False) -> int:
    """Grade every reference solution. Returns the number of failures."""
    absent = missing_packages()
    if absent:
        print(f'Missing packages: {", ".join(absent)}  ->  pip install -e ".[bench]"')
    todo = [t for t in tasks if network or t["task_id"] != "BigCodeBench/13"]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda t: eval_bcb_code(t["complete_prompt"] + t["canonical_solution"], t["test"]), todo))
    for t, (ok, err) in zip(todo, results):
        if not ok:
            print(f"NG {t['task_id']}: {err[:120]}")
    bad = sum(not ok for ok, _ in results)
    print(f"reference solutions: {len(todo) - bad}/{len(todo)} passed" + ("" if network else " (task 13 skipped)"))
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="Run the reference solutions through the grader")
    ap.add_argument("--network", action="store_true", help="With --check: also run task 13, which may contact a public FTP server")
    args = ap.parse_args()
    if args.out.is_file():
        tasks = json.loads(args.out.read_text(encoding="utf-8"))
        verify(tasks)
        print(f"{args.out.name}: already present, contents OK")
    else:
        tasks = fetch()
        args.out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{args.out.name}: downloaded {len(tasks)} tasks, contents OK")
    if args.check:
        sys.exit(1 if check(tasks, args.network) else 0)


if __name__ == "__main__":
    main()
