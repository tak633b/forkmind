#!/usr/bin/env python3
"""ForkMind v2.0 Single-Command Fleet Orchestrator (`fleet.py`).

Launches, monitors, and stops the full multi-specialist local AI stack in one command:
  - `forkmind up [--profile full|lite]`
  - `forkmind status`
  - `forkmind down`
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "forkmind.toml"
EXAMPLE_CONFIG = ROOT / "forkmind.example.toml"
PID_FILE = ROOT / ".forkmind_fleet.pids.json"


def _load_config(config_path: str | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else EXAMPLE_CONFIG)
    if not path.is_file():
        raise FileNotFoundError(f"Fleet config not found: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _probe_url(url: str, timeout: float = 2.0) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            dt = (time.perf_counter() - t0) * 1000.0
            return r.status == 200, dt, f"HTTP {r.status}"
    except Exception as e:
        return False, 0.0, str(e)[:40]


def _select_nodes(cfg: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    profiles = cfg.get("profiles", {})
    allowed = set(profiles.get(profile, [])) if profile in profiles else None
    nodes = cfg.get("nodes", [])
    if allowed is not None:
        nodes = [n for n in nodes if n.get("name") in allowed]
    return nodes


def fleet_status(config_path: str | None = None, profile: str = "full") -> list[dict[str, Any]]:
    cfg = _load_config(config_path)
    nodes = _select_nodes(cfg, profile)
    rows = []
    print(f"\nForkMind v2.0 Fleet Status (profile={profile})")
    print("-" * 78)
    print(f"{'Node':18s} | {'Role':20s} | {'State':8s} | {'Ping':8s} | Endpoint")
    print("-" * 78)
    for n in nodes:
        ok, ms, msg = _probe_url(n["health_url"])
        st = "UP" if ok else "DOWN"
        ping = f"{ms:5.1f}ms" if ok else "   -"
        print(f"{n['name']:18s} | {n.get('role', ''):20s} | {st:8s} | {ping:8s} | {n['health_url']}")
        rows.append({"name": n["name"], "role": n.get("role", ""), "up": ok, "ms": round(ms, 1), "url": n["health_url"]})
    print("-" * 78)
    return rows


def fleet_up(config_path: str | None = None, profile: str = "full", wait_sec: int = 90) -> None:
    cfg = _load_config(config_path)
    nodes = _select_nodes(cfg, profile)
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pids: dict[str, int] = {}
    if PID_FILE.is_file():
        try:
            pids = json.loads(PID_FILE.read_text(encoding="utf-8"))
        except Exception:
            pids = {}

    launched = []
    # Launch specialist peers first, then primary ForkMind core last
    ordered = [n for n in nodes if n.get("name") != "forkmind"] + [n for n in nodes if n.get("name") == "forkmind"]
    for n in ordered:
        name = n["name"]
        ok, ms, _ = _probe_url(n["health_url"])
        if ok:
            print(f"[fleet] {name:16s} ALREADY UP ({ms:.1f} ms) -> {n['health_url']}")
            continue
        cmd = n.get("cmd", "").strip()
        if not cmd:
            print(f"[fleet] {name:16s} SKIP (no cmd configured)")
            continue
        log_path = log_dir / f"{name}.log"
        lf = log_path.open("ab")
        proc = subprocess.Popen(
            cmd,
            shell=True,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        pids[name] = proc.pid
        launched.append(n)
        print(f"[fleet] {name:16s} STARTED (pid={proc.pid}) -> log: {log_path}")

    PID_FILE.write_text(json.dumps(pids, indent=2), encoding="utf-8")

    if launched:
        print(f"[fleet] Waiting up to {wait_sec}s for {len(launched)} node(s) to become healthy...")
        deadline = time.time() + wait_sec
        pending = {n["name"]: n for n in launched}
        while pending and time.time() < deadline:
            for name in list(pending.keys()):
                ok, ms, _ = _probe_url(pending[name]["health_url"])
                if ok:
                    print(f"[fleet] {name:16s} READY ({ms:.1f} ms)")
                    del pending[name]
            if pending:
                time.sleep(1.5)
        for name in pending:
            print(f"[fleet] WARNING: {name} did not report healthy within {wait_sec}s (check logs/{name}.log)")

    fleet_status(config_path=config_path, profile=profile)


def fleet_down() -> None:
    if not PID_FILE.is_file():
        print("[fleet] No managed PIDs found.")
        return
    pids = json.loads(PID_FILE.read_text(encoding="utf-8"))
    for name, pid in pids.items():
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
            print(f"[fleet] Stopped {name} (pid={pid})")
        except ProcessLookupError:
            print(f"[fleet] {name} (pid={pid}) already stopped")
        except Exception as e:
            print(f"[fleet] Failed to stop {name} (pid={pid}): {e}")
    try:
        PID_FILE.unlink()
    except Exception:
        pass
