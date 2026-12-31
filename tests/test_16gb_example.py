"""Checks for the 16 GB example configuration (nothing is launched)."""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fleet
import server

EXAMPLE = ROOT / "forkmind.16gb.example.toml"


def test_lite_profile_selects_every_node():
    cfg = fleet._load_config(str(EXAMPLE))
    nodes = fleet._select_nodes(cfg, "lite")
    assert [n["name"] for n in nodes] == ["neutrino2", "smolswarm9b", "forkmind"]
    assert all(n["health_url"].startswith("http://127.0.0.1:") for n in nodes)


def test_server_accepts_the_example_command_line(monkeypatch):
    cmd = next(n["cmd"] for n in fleet._load_config(str(EXAMPLE))["nodes"] if n["name"] == "forkmind")
    argv = shlex.split(cmd)
    seen = {}

    class _Stop(Exception):
        pass

    def _state(*args, **kw):
        seen.update(kw)
        raise _Stop

    calls = []
    monkeypatch.setattr(server, "ForkMindState", _state)
    monkeypatch.setattr(server.mx, "set_memory_limit", lambda n: calls.append(("memory", n)))
    monkeypatch.setattr(server.mx, "set_wired_limit", lambda n: calls.append(("wired", n)))
    monkeypatch.setattr(sys, "argv", argv[1:])
    with pytest.raises(_Stop):
        server.main()
    assert seen["swarm_model"] == "smolswarm-9b" and seen["draft_model_dir"] is None
    assert calls == [("memory", int(1.5 * 1024**3)), ("wired", 1024**3)]


def test_memory_limit_is_off_by_default_and_validated():
    assert server.apply_mlx_memory_limit(None) is None
    with pytest.raises(SystemExit):
        server.apply_mlx_memory_limit(0.2)
