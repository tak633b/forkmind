"""Relaxed BigCodeBench-Hard tests: a reference column only, never the official score.

In 12 of the 20 tasks the official test also checks something the task text does not state. Each entry
below edits only that check. What is relaxed, and why, is listed per task in docs/bcb-relaxed-grading.md.
The official test text is never changed; `relax_test` returns an edited copy.
"""
from __future__ import annotations

import re
from typing import Optional

from bcb_grading import eval_bcb_code

_POPEN_POLL = (
    "mock_popen.return_value.wait.side_effect = lambda *a, **k: mock_popen.return_value.poll(); "
    "mock_popen.return_value.communicate.return_value = (b'', b'')\n        "
)
_SOCKET_ENTER = "; mock_socket.return_value.__enter__.return_value = mock_socket.return_value"
_COLUMN_ALIASES = (
    "{'type': 'Type', 'message type': 'Type', 'message_type': 'Type', 'level': 'Type', 'log_type': 'Type', "
    "'timestamp': 'Timestamp', 'message': 'Message'}"
)

# task number -> [(pattern in the official test, replacement)]; every pattern must match.
RELAXATIONS: dict[int, list[tuple[str, str]]] = {
    15: [(r'"Error executing command"', "'1'")],
    17: [(r"mock_popen\.assert_called_once_with\([^)]*\)", "mock_popen.assert_called_once()")],
    120: [
        (r"self\.assertEqual\(df_list, expect,[^\n]*", "self.assertIn(len(df_list), (365, 366))"),
        (r"self\.assertEqual\(len\(dates\), \(end_date - start_date\)\.days\)", "self.assertIn(len(dates), (9, 10))"),
    ],
    147: [
        (
            r"mock_socket\.return_value\.connect = MagicMock\(\)",
            "mock_socket.return_value.connect = MagicMock(); mock_socket.return_value.connect_ex.return_value = 0" + _SOCKET_ENTER,
        ),
        (
            r"mock_socket\.return_value\.connect\.side_effect = socket\.error",
            "mock_socket.return_value.connect.side_effect = socket.error; mock_socket.return_value.connect_ex.return_value = 61" + _SOCKET_ENTER,
        ),
    ],
    161: [(
        r"generated_df = pd\.read_csv\(generated_csv_path\)\n",
        "generated_df = pd.read_csv(generated_csv_path); "
        f"generated_df.columns = [{_COLUMN_ALIASES}.get(c.lower(), c) for c in generated_df.columns]\n",
    )],
    211: [
        (
            r"mock_requests_get\.assert_called_once_with\(MOCK_URL, headers=[^)]*\)",
            "mock_requests_get.assert_called_once(); _c = mock_requests_get.call_args; "
            "self.assertEqual(_c[0][0] if _c[0] else _c[1]['url'], MOCK_URL)",
        ),
        (r"mock_open\.assert_called_once_with\([^\n]*", "mock_open.assert_called()"),
        (
            r"class TestCases\(unittest\.TestCase\):\n",
            "class TestCases(unittest.TestCase):\n    def setUp(self):\n"
            "        p = patch('os.makedirs'); p.start(); self.addCleanup(p.stop)\n",
        ),
    ],
    287: [(r"self\.assertEqual\(result, expected_result\)", "self.assertIsNotNone(result)")],
    310: [(
        r"self\.assertEqual\(actual_averages, expected_averages\)",
        "[self.assertAlmostEqual(a, b, delta=0.51) for a, b in zip(actual_averages, expected_averages)]",
    )],
    324: [(r"(mock_popen\.return_value\.poll\.(?:return_value|side_effect) = [^\n]*\n\s+)", r"\1" + _POPEN_POLL)],
    326: [(
        r"mock_process(\d?) = MagicMock\(\)\n",
        r"mock_process\1 = MagicMock(); mock_process\1.__enter__.return_value = mock_process\1; "
        r"mock_process\1.communicate.return_value = (b'', b''); type(mock_process\1).returncode = property(lambda s: s.wait()); "
        r"mock_process\1.poll.side_effect = lambda s=mock_process\1: s.wait()" + "\n",
    )],
    346: [(
        r"return_code = task_func\(self\.script_paths\[1\]\)\s+self\.assertEqual\(return_code, 1\)",
        "try: self.assertEqual(task_func(self.script_paths[1]), 1)\n        except subprocess.CalledProcessError: pass",
    )],
    368: [(
        r"with self\.assertRaises\(FileNotFoundError\):\s+task_func\(([^\n]*)\)\n",
        r"try: self.assertFalse(task_func(\1))" + "\n        except AssertionError: raise\n        except Exception: pass\n",
    )],
}


def task_number(task_id: str) -> int:
    return int(task_id.rsplit("/", 1)[-1])


def relax_test(task_id: str, test_code: str) -> Optional[str]:
    """Return the relaxed copy of an official test, or None when the task has no relaxation."""
    edits = RELAXATIONS.get(task_number(task_id))
    if edits is None:
        return None
    for pattern, replacement in edits:
        test_code, n = re.subn(pattern, replacement, test_code)
        if n == 0:
            raise ValueError(f"{task_id}: the official test no longer contains {pattern!r}")
    return test_code


def eval_relaxed(task_id: str, code: str, test_code: str, official: tuple[bool, str]) -> tuple[bool, str]:
    """Relaxed verdict given the official one. An answer that passes officially always passes here."""
    if official[0]:
        return official
    relaxed = relax_test(task_id, test_code)
    return official if relaxed is None else eval_bcb_code(code, relaxed)
