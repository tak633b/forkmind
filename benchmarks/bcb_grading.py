"""BigCodeBench grader shared by every benchmark script in this repo.

Why the limit is 60 s: the reference solution of BigCodeBench/17 sleeps for 15 s, and answers to
BigCodeBench/13 may wait for a real FTP server, so the former 8 s limit failed correct answers.
The official harness allows 240 s per task; the same environment variable overrides the limit here.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

DEFAULT_TIMEOUT_SEC = 60.0
TIMEOUT_ENV = "BIGCODEBENCH_TIMEOUT_PER_TASK"


def grading_timeout() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SEC
    value = float(raw)
    if not value > 0:
        raise ValueError(f"{TIMEOUT_ENV} must be positive, got {raw!r}")
    return value


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill the test process and whatever it started (an orphaned child would keep the pipes open)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def eval_bcb_code(code: str, test_code: str, timeout_sec: Optional[float] = None) -> tuple[bool, str]:
    """Run the official unittest suite against `code` in a subprocess inside a throwaway directory."""
    if not code.strip():
        return False, "EmptyCode"
    limit = grading_timeout() if timeout_sec is None else float(timeout_sec)
    full = code + "\n\n" + test_code + "\n\nif __name__ == '__main__':\n    unittest.main()\n"
    with tempfile.TemporaryDirectory(prefix="bcb_", ignore_cleanup_errors=True) as workdir:
        script = Path(workdir) / "bcb_task.py"
        script.write_text(full, encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [sys.executable, str(script)],
                cwd=workdir,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError as e:
            return False, str(e)
        try:
            out, err = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.communicate()
            return False, "TimeoutError"
        if proc.returncode == 0:
            return True, "OK"
        lines = (err or out).strip().splitlines()
        return False, lines[-1] if lines else f"exit {proc.returncode}"
