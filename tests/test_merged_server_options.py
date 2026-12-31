"""The 16 GB options and External Backend Mode must work together in server.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server

EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}
PEERS = dict(
    peer_url="http://127.0.0.1:9/v1", peer_model="p", peer_extra_body=EXTRA,
    council_judge_url="http://127.0.0.1:9/v1", council_judge_model="j", council_judge_extra_body={"a": 1},
    swarm_url="http://127.0.0.1:9/v1", swarm_model="s", swarm_extra_body={"b": 2},
)


def test_extra_bodies_reach_the_peers_in_external_backend_mode(tmp_path):
    state = server.ForkMindState("", None, None, memory_dir=str(tmp_path), backend_url="http://127.0.0.1:9", **PEERS)
    try:
        assert state.engine is None and state.gradient_memory_stats()["enabled"] is False
        assert state.peer.extra_body == EXTRA
        assert state.council_judge.extra_body == {"a": 1}
        assert state.swarm_peer.extra_body == {"b": 2}
    finally:
        state.ontology.close()


def test_server_imports_without_mlx_and_rejects_the_memory_limit():
    code = (
        "import sys; sys.modules['mlx'] = None; sys.modules['mlx.core'] = None\n"
        "import server\n"
        "assert server.mx is None and server.ForkMindEngine is None\n"
        "assert server.apply_mlx_memory_limit(None) is None\n"
        "server.apply_mlx_memory_limit(1.5)"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode != 0 and "needs mlx" in out.stderr, out.stderr
