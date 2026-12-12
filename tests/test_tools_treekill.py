"""T20 verification: sandbox process-tree kill and child-spawn gate."""
import ctypes
import json
import os
import subprocess
import sys
import time

import pytest

import tools as tools_mod
from tools import ToolRegistry


def _pid_alive_win(pid: int) -> bool:
    k32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == STILL_ACTIVE
        return True
    finally:
        k32.CloseHandle(handle)


def _pid_alive_posix(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_for_pids(parent_file, child_file, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if parent_file.exists() and child_file.exists():
            try:
                p_pid = int(json.loads(parent_file.read_text(encoding="utf-8"))["pid"])
                c_pid = int(json.loads(child_file.read_text(encoding="utf-8"))["pid"])
                return p_pid, c_pid
            except (json.JSONDecodeError, KeyError, ValueError):
                pass
        time.sleep(0.1)
    raise AssertionError("parent/child never reported pids")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows tree-kill verification")
def test_windows_stop_sandbox_process_kills_entire_tree(tmp_path):
    parent_file = tmp_path / "parent.pid"
    child_file = tmp_path / "child.pid"
    child_code = (
        "import json, os, pathlib, time; "
        f"pathlib.Path({str(child_file)!r}).write_text(json.dumps({{'pid': os.getpid()}}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    parent_code = (
        "import json, os, pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"pathlib.Path({str(parent_file)!r}).write_text(json.dumps({{'pid': os.getpid()}}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", parent_code])
    try:
        parent_pid, child_pid = _wait_for_pids(parent_file, child_file)
        assert parent_pid == proc.pid
        assert _pid_alive_win(parent_pid)
        assert _pid_alive_win(child_pid)

        ToolRegistry._stop_sandbox_process(proc, force=False)
        ToolRegistry._reap_sandbox_process(proc)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (_pid_alive_win(parent_pid) or _pid_alive_win(child_pid)):
            time.sleep(0.1)

        assert not _pid_alive_win(parent_pid), "ORPHAN: parent survived"
        assert not _pid_alive_win(child_pid), "ORPHAN: child survived"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows timeout orphan verification")
def test_windows_run_code_timeout_leaves_no_orphan_sandbox(monkeypatch):
    seen_pids = []
    real_popen = tools_mod.subprocess.Popen

    def _spy_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        seen_pids.append(proc.pid)
        return proc

    monkeypatch.setattr(tools_mod.subprocess, "Popen", _spy_popen)
    code = "import time\nwhile True:\n    time.sleep(1)\n"
    res = ToolRegistry.run_code(code, domain="General Discourse", timeout=2)
    assert res.get("status") == "error" and res.get("reason") == "timeout", res
    assert seen_pids, "expected run_code to spawn a sandbox subprocess"
    time.sleep(0.2)
    leftover = [pid for pid in seen_pids if _pid_alive_win(pid)]
    assert not leftover, f"ORPHANED SANDBOXES: {leftover}"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group tree-kill")
def test_posix_stop_sandbox_process_kills_entire_tree(tmp_path):
    parent_file = tmp_path / "parent.pid"
    child_file = tmp_path / "child.pid"
    child_code = (
        "import json, os, pathlib, time; "
        f"pathlib.Path({str(child_file)!r}).write_text(json.dumps({{'pid': os.getpid()}}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    parent_code = (
        "import json, os, pathlib, subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"pathlib.Path({str(parent_file)!r}).write_text(json.dumps({{'pid': os.getpid()}}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
    try:
        parent_pid, child_pid = _wait_for_pids(parent_file, child_file)
        assert parent_pid == proc.pid
        assert _pid_alive_posix(parent_pid)
        assert _pid_alive_posix(child_pid)

        ToolRegistry._stop_sandbox_process(proc, force=False)
        ToolRegistry._reap_sandbox_process(proc)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (_pid_alive_posix(parent_pid) or _pid_alive_posix(child_pid)):
            time.sleep(0.1)

        assert not _pid_alive_posix(parent_pid), "ORPHAN: parent survived"
        assert not _pid_alive_posix(child_pid), "ORPHAN: child survived"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_sandbox_process_gate_blocks_child_spawn():
    spawn_code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print('spawned', p.pid)\n"
        "time.sleep(60)\n"
    )
    res = ToolRegistry.run_code(spawn_code, domain="General Discourse", timeout=5)
    assert res.get("status") == "error", res
    assert "PermissionError" in res.get("message", ""), res
