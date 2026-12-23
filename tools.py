'''
this is where the tools get called to and run
'''


import ast
import builtins
import os
import re
import shutil
import sys
import signal
import subprocess
import json
import logging
import inspect
import math
import secrets
import traceback
import tempfile
import threading
import time
import warnings
import zlib
import difflib
from typing import Dict, Any, Optional, Union, Tuple
from text_utils import normalize_identifier

# Optional heavy domain imports - handled gracefully if missing or during environment boot
try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import sympy
except ImportError:
    sympy = None

# Configure logging to capture tool-level security breaches and failures
logger = logging.getLogger("Hive.Tools")

# Global Semaphore to prevent host-level File Descriptor & Process exhaustion (Edge Case 4)
MAX_CONCURRENT_TOOLS = 8
tool_semaphore = threading.Semaphore(MAX_CONCURRENT_TOOLS)

# Controlled root for all agent file writes — never the process cwd
SAFE_WRITE_ROOT = os.path.join(tempfile.gettempdir(), "hive_outputs")
os.makedirs(SAFE_WRITE_ROOT, exist_ok=True)

# FIX (safe_read_file jailing): safe_read_file previously took filepath
# as-is with zero containment -- the "safe" in its name only ever covered
# truncation behavior (Edge Case 6), not path restriction, meaning any
# agent could read arbitrary host files (/etc/passwd, SSH keys, env files,
# etc). Reads are now jailed the same way writes already are. If agents
# legitimately need to read files they didn't write themselves (e.g.
# user-supplied inputs), point this at a broader shared root and copy
# inputs into it rather than opening the read root to the whole
# filesystem.
SAFE_READ_ROOT = os.path.join(tempfile.gettempdir(), "hive_inputs")
os.makedirs(SAFE_READ_ROOT, exist_ok=True)
SANDBOX_FIXTURE_ROOT: Optional[str] = None

# Maximum bytes permitted for a single write_file call
WRITE_FILE_MAX_BYTES = 10_000_000  # 10 MB

# Maximum bytes permitted for a single safe_read_file call. Clamping
# max_bytes to this ceiling closes the f.read(-1) full-file bypass: an
# agent-supplied negative max_bytes previously made read() ignore the
# truncation cap entirely, and an absurdly large value defeated it in
# practice. See the FIX note in safe_read_file.
SAFE_READ_MAX_BYTES = 1_000_000  # 1 MB

# Maximum on-disk bytes permitted for a query_dataframe target. Applied as
# a pre-flight os.path.getsize gate BEFORE any pandas reader is invoked,
# so an oversized csv/json/xlsx (including a zip-bomb-shaped xlsx archive)
# is rejected without pandas ever opening or decompressing it. See the
# FIX note in query_dataframe.
QUERY_FILE_MAX_BYTES = 100 * 1024 * 1024  # 100 MB

# T19: per-stream capture ceiling for run_code sandbox output. A runaway
# print loop used to stream unbounded stdout/stderr into
# process.communicate()'s buffers -- host memory grew without limit and
# the orchestrator's context got flooded. communicate() cannot cap
# output, so run_code now reads through capped reader threads that kill
# the sandbox the moment a stream exceeds this ceiling (status "error",
# reason "output_overflow").
MAX_CAPTURE_BYTES = 1_000_000  # 1 MB per stream (stdout and stderr)

# VULN: subprocess.Popen with no `env=` argument inherits the FULL parent
# environment -- every secret the orchestrator process holds (HF tokens,
# API keys, cloud credentials) was directly readable inside the sandbox
# via os.environ, and run_code's stdout is returned straight to the
# calling agent. A single `print(dict(os.environ))` was a complete,
# network-free exfiltration path. The sandbox subprocess now gets an
# explicit minimal environment instead of inherit-by-default: enough to
# start the interpreter and resolve imports, nothing the host process
# was holding secrets in.
_SANDBOX_ENV_ALLOWLIST = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "PYTHONIOENCODING")
SANDBOX_ENV = {k: v for k, v in os.environ.items() if k in _SANDBOX_ENV_ALLOWLIST}
SANDBOX_ENV.setdefault("PYTHONIOENCODING", "utf-8")
# Without it each process prints a set of strings in another order.
SANDBOX_ENV["PYTHONHASHSEED"] = "0"

# Allowed character set for agent_id in write_file. Restricting to
# [A-Za-z0-9_-] guarantees an agent-supplied id can never smuggle path
# separators, '..', or other filesystem-hostile characters into the
# output filename (see the agent_id validation in write_file).
AGENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Tools that are unconditionally blocked for specific domains
BLOCKED_TOOLS_BY_DOMAIN: Dict[str, set] = {
    # Legal domain has no legitimate reason to execute arbitrary code, and doing so
    # would be a compliance liability vector.
    "Legal & Compliance Analysis": {"run_code"},
}


def _validate_int_arg(name: str, value: Any, min_v: int, max_v: int, default: int) -> int:
    """
    Validates and coerces an integer argument. Rejects bools and non-integer floats.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"Argument '{name}' must be an integer, got bool")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"Argument '{name}' must be an integer, got non-integer float {value!r}")
        coerced = int(value)
    else:
        try:
            coerced = int(value)
        except (TypeError, ValueError):
            raise ValueError(f"Argument '{name}' must be an integer, got {type(value).__name__}")

    if not (min_v <= coerced <= max_v):
        raise ValueError(f"Argument '{name}' must be in range [{min_v}, {max_v}], got {coerced}")

    return coerced


def _assert_within_root(path: str, root: str) -> str:
    """
    Resolves `path` and verifies it is strictly inside `root` (case-insensitive on Windows).
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError(
            f"Read rejected: path is outside the permitted read root. "
            f"Files must live under {root}."
        )
    resolved = os.path.realpath(path)
    allowed_root = os.path.realpath(root)
    norm_resolved = os.path.normcase(resolved)
    norm_root = os.path.normcase(allowed_root)
    try:
        inside = os.path.commonpath([norm_root, norm_resolved]) == norm_root
    except ValueError:
        inside = False
    if not inside or norm_resolved == norm_root:
        raise ValueError(
            f"Read rejected: path is outside the permitted read root. "
            f"Files must live under {root}."
        )
    return resolved


# Hard cap on the base timeout for run_code. Previously an agent-supplied help
# timeout flowed unvalidated into subprocess.communicate(timeout=...): a
# huge value (10**6, 10**9, ...) multiplied by the domain scale into an
# effectively unbounded wall-clock budget -- one runaway script ran for
# ~11 days before being killed externally. Anything outside [1, 120] is
# now rejected as a tool error; the domain scale applies on top of the
# clamped base.
MAX_BASE_TIMEOUT = 120

# Per-domain timeout multipliers applied on top of the base timeout in run_code
DOMAIN_TIMEOUT_SCALE: Dict[str, float] = {
    "Theoretical Mathematics": 2.0,
    "Aerospace & Automation": 1.8,
    "Electrical & Computer Engineering": 1.6,
    "Chemical Engineering & Materials": 1.5,
    "Mechanical Engineering": 1.5,
    "Finance & Quantitative Analysis": 1.4,
    "Biomedical & Life Sciences": 1.3,
    "Computer Science": 1.2,
    "Data Engineering": 1.2,
    "Software Engineering": 1.1,
    "Legal & Compliance Analysis": 1.0,
    "Professional Communications": 1.0,
    "General Discourse": 1.0,
}

_FRAME_HEADER_RE = re.compile(r'^File "([^"]+)", line (\d+)(?:, in (.+))?$')


def _normalize_domain(domain: Any) -> str:
    """Extract and canonicalize macro-discipline from phaser strings like
    'Legal & Compliance Analysis > Corporate Law (Focus: ...)'."""
    if not isinstance(domain, str) or not domain.strip():
        return "General Discourse"
    macro = domain.split(">", 1)[0].strip()
    known = (
        tuple(DOMAIN_TIMEOUT_SCALE.keys())
        + tuple(BLOCKED_TOOLS_BY_DOMAIN.keys())
    )
    if macro in known:
        return macro
    folded = macro.casefold()
    for key in known:
        if key.casefold() == folded:
            return key
    return macro


# Name of the file every sandbox script is written to; traceback frames
# referencing it are the agent's own code (offset by the preambles), anything
# else is a library frame.
SANDBOX_SCRIPT_NAME = "sandbox_executor.py"


class TracebackSummarizer:
    """
    Mitigates Edge Case 3 (The Traceback Noise Trap).
    Strips raw system paths, local directories, and generic Python boilerplate
    from exceptions to prevent noise pollution in latent embeddings or LLM contexts.
    """

    @staticmethod
    def summarize(raw_stderr: str, line_offset: int = 0) -> str:
        """
        `line_offset` is the number of preamble lines assemble_script prepended
        ahead of the agent's own code. Traceback line numbers are absolute in
        the assembled file, so without subtracting it the agent is told its
        SyntaxError is on "line 214" of a 6-line script -- a number it cannot
        map onto anything it wrote, which is worse than no number at all.
        Frames that resolve above the agent's code (a crash inside a preamble)
        keep their absolute number and are labelled as sandbox-internal.

        PATCH 53: (a) with a traceback present, the exception line is the last
        unindented line that is not traceback scaffolding, colon or not -- a
        bare `AssertionError` / `ValueError` used to be skipped, leaving
        "CRASH VERDICT: Traceback (most recent call last):". (b) Every frame
        is recorded; the location reported is the agent's own last frame (the
        sandbox script), with the file the error was actually raised in
        appended, instead of only the deepest (often library) frame.
        """
        if not raw_stderr:
            return ""

        lines = raw_stderr.strip().split('\n')
        exception_detail = "Unknown Exception"

        # PATCH 53: every frame as [file_name, line_no, func_name, executed_code].
        frames = []
        saw_traceback = False
        # PATCH 53: index of the last 'File "' line, where the last frame
        # block starts; the exception line is the first real line after it.
        last_frame_index = None

        for index, line in enumerate(lines):
            line_stripped = line.strip()

            if line_stripped == "Traceback (most recent call last):":
                saw_traceback = True

            frame_m = _FRAME_HEADER_RE.match(line_stripped)
            if frame_m:
                file_name = os.path.basename(frame_m.group(1))
                line_no = f"line {frame_m.group(2)}"
                func_name = f"in {frame_m.group(3).strip()}" if frame_m.group(3) else ""
                frames.append([file_name, line_no, func_name, ""])
                last_frame_index = index

            # A caret/tilde marker line ("      ^^^^") is indented like source
            # but is not source. Left unguarded it overwrote the offending line
            # it was pointing at -- so every SyntaxError reached the agent as
            # "Executed Code: '^'", i.e. with the one piece of information it
            # needed to fix the call stripped out.
            elif line.startswith("    ") and not set(line_stripped) <= set("^~ "):
                # PATCH 53: the snippet belongs to the frame it is printed under.
                if frames:
                    frames[-1][3] = f" Executed Code: '{line_stripped}'"

            elif ":" in line and not line.startswith(" "):
                # PATCH 53: kept only for stderr with no traceback at all (no
                # header, no frame); with a traceback the rule below decides.
                exception_detail = line_stripped

        # PATCH 53: the exception line is the FIRST unindented, non-scaffolding
        # line after the last frame block (so the last traceback of a chain
        # wins, and exception notes / continuation lines of a multi-line
        # message after it are ignored). With a traceback header but no
        # parsable frame, the last such line in the whole stderr is used.
        def _is_scaffolding(text: str) -> bool:
            return (
                text == "Traceback (most recent call last):"
                or text.startswith("During handling of the above exception")
                or text.startswith("The above exception was the direct cause")
                or text.startswith('File "')
            )

        if frames or saw_traceback:
            if last_frame_index is not None:
                candidates = lines[last_frame_index + 1:]
            else:
                candidates = list(reversed(lines))
            for line in candidates:
                if not line.strip() or line[0].isspace():
                    continue
                stripped = line.strip()
                if _is_scaffolding(stripped):
                    continue
                exception_detail = stripped
                break

        # PATCH 53: report the agent's own last frame; name where the error
        # was actually raised. Own = the last sandbox-script frame whose
        # absolute line is past the preamble (with no offset, any sandbox
        # frame). The sandbox guards live in the same file, inside the
        # preamble, so without the line check a tripped guard was reported
        # as the location instead of the agent's line that tripped it.
        # No frame past the preamble -> previous behaviour (last sandbox
        # frame, else the deepest frame, library lines not rebased).
        def _absolute_line(frame) -> int:
            match = re.search(r"line\s+(\d+)", frame[1])
            return int(match.group(1)) if match else 0

        def _in_preamble(frame) -> bool:
            return (
                frame[0] == SANDBOX_SCRIPT_NAME
                and bool(line_offset)
                and _absolute_line(frame) <= line_offset
            )

        offending_line = "Unknown Line"
        if frames:
            sandbox_frames = [f for f in frames if f[0] == SANDBOX_SCRIPT_NAME]
            agent_frames = [f for f in sandbox_frames if not _in_preamble(f)]
            own = agent_frames[-1] if agent_frames else (
                sandbox_frames[-1] if sandbox_frames else None
            )
            deepest = frames[-1]
            reported = own if own is not None else deepest
            file_name, line_no, func_name, executed_code = reported
            if line_offset and file_name == SANDBOX_SCRIPT_NAME:
                line_no = TracebackSummarizer._rebase_line_number(
                    line_no, line_offset
                )
            offending_line = f"[{file_name} -> {line_no} {func_name}]" + executed_code
            if own is not None and deepest is not own:
                if agent_frames and _in_preamble(deepest):
                    offending_line += " (raised inside the sandbox preamble)"
                else:
                    offending_line += f" (raised inside {deepest[0]})"
        summary_lines = []

        if exception_detail != "Unknown Exception":
            summary_lines.append(f"CRASH VERDICT: {exception_detail}")
        if offending_line != "Unknown Line":
            summary_lines.append(f"LOCATION OF FAILURE: {offending_line}")

        if not summary_lines:
            non_empty_lines = [l for l in lines if l.strip()]
            return (
                f"Raw Error Summary: {non_empty_lines[-1]}"
                if non_empty_lines
                else "Process terminated without error output."
            )

        return " | ".join(summary_lines)

    @staticmethod
    def _rebase_line_number(line_no: str, line_offset: int) -> str:
        """'line 214' -> 'line 7 of your code' given the preamble offset."""
        match = re.search(r"line\s+(\d+)", line_no)
        if not match:
            return line_no
        absolute = int(match.group(1))
        relative = absolute - line_offset
        if relative < 1:
            return f"line {absolute} (inside the sandbox preamble, not your code)"
        return f"line {relative} of your code"


def script_seed(code: str) -> int:
    """The random seed a sandbox script runs with."""
    return zlib.crc32(str(code).encode("utf-8", "replace"))


_ADDRESS_RE = re.compile(r"\bat 0x[0-9a-fA-F]{6,}")


def _without_run_details(text: str, sandbox_dir: str) -> str:
    """Script output without what changes on every run: the temporary folder's
    name and object addresses ("<function f at 0x7f...>")."""
    for path in (os.path.realpath(sandbox_dir), sandbox_dir):
        text = text.replace(path.replace("\\", "\\\\"), "<sandbox>").replace(path, "<sandbox>")
    return _ADDRESS_RE.sub("at 0x...", text)


class CodeSandboxManager:
    """
    Guarantees sandboxed execution space and runtime restrictions.
    Addresses Edge Case 1 (File System Suicide) and Edge Case 2 (Network Exfiltration).
    Addresses Edge Case 5 (Floating-Point Catastrophes) via automatic domain preambles.
    """

    NETWORK_GATING_PREAMBLE = """
import socket

def _secure_connect_block(*args, **kwargs):
    raise ConnectionRefusedError(
        "Project Hive Security Protocol Violation: "
        "External network exfiltration is strictly prohibited in this agent context."
    )

# ── Python subclass level (socket.socket) ───────────────────────────────
# socket.socket is a mutable Python heap type: direct method replacement
# works and shadows the C implementations for every instance.
socket.socket.connect = _secure_connect_block
socket.socket.connect_ex = _secure_connect_block
socket.socket.send = _secure_connect_block
socket.socket.sendto = _secure_connect_block
socket.socket.sendall = _secure_connect_block
if hasattr(socket.socket, "sendmsg"):  # sendmsg is not available on Windows
    socket.socket.sendmsg = _secure_connect_block
socket.create_connection = _secure_connect_block
socket.getaddrinfo = _secure_connect_block

# ── DNS resolution functions (Python level) ─────────────────────────────
# gethostbyname / gethostbyname_ex / gethostbyaddr / getfqdn are Python
# wrappers in the socket namespace -- direct patch works. DNS is a
# first-class exfiltration channel (covert lookups, DNS tunneling), so
# every resolution entrypoint is gated, not just the connect family.
# getfqdn internally calls gethostbyaddr: both are patched, so it can
# never fall through to a live lookup.
socket.gethostbyname = _secure_connect_block
socket.gethostbyname_ex = _secure_connect_block
socket.gethostbyaddr = _secure_connect_block
socket.getfqdn = _secure_connect_block

# ── C module level (_socket) ────────────────────────────────────────────
# _socket functions are plain module attributes: direct patch works.
socket._socket.getaddrinfo = _secure_connect_block
# The Python wrappers above delegate to _socket.gethostbyname(_ex) /
# _socket.gethostbyaddr -- without patching the C functions too, a direct
# call socket._socket.gethostbyname('...') would bypass the gate.
# (getfqdn is pure-Python and has no C counterpart.)
socket._socket.gethostbyname = _secure_connect_block
socket._socket.gethostbyname_ex = _secure_connect_block
socket._socket.gethostbyaddr = _secure_connect_block
# On POSIX, _socket.socketpair returns raw C-type instances whose methods
# the class-level gate cannot reach -- block the function outright. No-op
# on Windows where the attribute does not exist.
if hasattr(socket._socket, "socketpair"):
    socket._socket.socketpair = _secure_connect_block

# ── C class level (_socket.socket) ──────────────────────────────────────
# socket._socket.socket is a STATIC C type -- its methods are immutable
# (TypeError: cannot set attribute of immutable type), so the unbound-call
# bypass socket._socket.socket.connect(sock, addr) cannot be closed by
# direct assignment. Instead the module attribute is replaced with a gated
# subclass carrying the same blocks: unbound calls AND sockets created via
# socket._socket.socket(...) both resolve to the overrides. socket.SocketType
# is the same C class aliased in the socket namespace and must point at the
# gate too.
class _GatedSocket(socket._socket.socket):
    connect = _secure_connect_block
    connect_ex = _secure_connect_block
    send = _secure_connect_block
    sendto = _secure_connect_block
    sendall = _secure_connect_block
    if hasattr(socket._socket.socket, "sendmsg"):
        sendmsg = _secure_connect_block

socket._socket.socket = _GatedSocket
socket.SocketType = _GatedSocket
"""

    PROCESS_GATING_PREAMBLE = """
import os as _os_gate
import subprocess as _subprocess_gate

def _secure_process_block(*args, **kwargs):
    raise PermissionError(
        "Project Hive Security Protocol Violation: "
        "Spawning subprocesses or child processes is strictly prohibited in "
        "this agent context (nested processes can bypass network isolation)."
    )

# subprocess module: block every process-creation entrypoint
_subprocess_gate.Popen = _secure_process_block
_subprocess_gate.run = _secure_process_block
_subprocess_gate.call = _secure_process_block
_subprocess_gate.check_call = _secure_process_block
_subprocess_gate.check_output = _secure_process_block

# os module: block system() and every fork/exec/spawn family entrypoint
_os_gate.system = _secure_process_block
_os_gate.popen = _secure_process_block
for _attr in (
    "fork", "forkpty",
    "exec", "execl", "execle", "execlp", "execlpe",
    "execv", "execve", "execvp", "execvpe",
    "posix_spawn", "posix_spawnp",
    "spawnl", "spawnle", "spawnlp", "spawnlpe",
    "spawnv", "spawnve", "spawnvp", "spawnvpe",
):
    if hasattr(_os_gate, _attr):
        setattr(_os_gate, _attr, _secure_process_block)

# ── C level (POSIX): _posixsubprocess.fork_exec (T13) ─────────────
# subprocess.Popen delegates to the C _posixsubprocess.fork_exec on
# POSIX; a direct call bypasses the Python-level Popen patch above.
# The module is POSIX-only, so the import is guarded.
try:
    import _posixsubprocess as _posixsubprocess_gate
    _posixsubprocess_gate.fork_exec = _secure_process_block
except ImportError:
    pass

# ── C level (Windows): _winapi.CreateProcess + os.startfile (T14) ─
# On Windows, subprocess.Popen delegates to the C _winapi.CreateProcess;
# a direct call bypasses the Popen patch. os.startfile launches files
# through the shell. Both are Windows-only, so they are guarded.
try:
    import _winapi as _winapi_gate
    _winapi_gate.CreateProcess = _secure_process_block
except ImportError:
    pass
if hasattr(_os_gate, "startfile"):
    _os_gate.startfile = _secure_process_block

# ── ctypes: C-level escape hatch (T15) ────────────────────────────
# ctypes lets agent code dlopen() libc/kernel32 directly and call
# fork()/exec()/system()/CreateProcessW(), bypassing every Python-level
# gate above -- so the loaders themselves are blocked, plus the C
# functions they delegate to (_ctypes.dlopen on POSIX, _ctypes.LoadLibrary
# on Windows) to close the wrapper-bypass class of bypass. NOTE: legit
# ctypes users (lazy platform-lib loads) will be broken by this and must
# be reviewed/whitelisted; the OS-level backend (Phase F) is the real
# fix -- this in-process block is defense in depth only.
try:
    import ctypes as _ctypes_gate
    import _ctypes as _ctypes_c_gate
    _ctypes_gate.CDLL = _secure_process_block
    _ctypes_gate.PyDLL = _secure_process_block
    _ctypes_gate.WinDLL = _secure_process_block
    _ctypes_gate.OleDLL = _secure_process_block
    _ctypes_gate.cdll = _secure_process_block
    _ctypes_gate.windll = _secure_process_block
    _ctypes_gate.oledll = _secure_process_block
    _ctypes_gate.pythonapi = _secure_process_block
    if hasattr(_ctypes_c_gate, "dlopen"):        # POSIX
        _ctypes_c_gate.dlopen = _secure_process_block
    if hasattr(_ctypes_c_gate, "LoadLibrary"):   # Windows
        _ctypes_c_gate.LoadLibrary = _secure_process_block
except ImportError:
    pass
"""

    FILE_GATING_PREAMBLE = """
# ── Filesystem gating (VULN: unrestricted file I/O in run_code) ─────────
# Network, process-spawn, and reload are gated above, but nothing
# previously restricted plain filesystem calls inside the sandbox. Agent
# code runs as a real OS subprocess (sys.executable on a temp script) with
# no chroot/namespace/seccomp boundary, so open()/os.remove()/shutil.*
# had full read/write/delete access to anything the host OS user can
# reach -- SSH keys, other users' files, the orchestrator's own source --
# entirely bypassing the SAFE_READ_ROOT/SAFE_WRITE_ROOT jails that
# safe_read_file/write_file enforce. Worse, run_code's stdout is returned
# directly to the calling agent (and from there, to the model), so a
# single `print(open('/home/user/.ssh/id_rsa').read())` was a complete
# exfiltration path with no network access required at all.
#
# Fix: open()/io.open()/os.open() are wrapped to resolve the target's
# realpath and reject anything outside two allowed roots: the sandbox's
# own ephemeral cwd (a fresh tempfile.TemporaryDirectory() per run_code
# call, deleted on return -- full read/write) and SAFE_READ_ROOT
# (read-only). The second is not a containment relaxation: SAFE_READ_ROOT
# is the same directory safe_read_file already serves whole-file reads
# from, and query_dataframe's "query" action must hand its already
# size-gated, already-jailed target path to a pandas reader running
# inside this exact sandbox -- without it, that legitimate host-generated
# script would be indistinguishable from an escape attempt and blocked
# along with it. Destructive/rename ops (os.remove, os.unlink, os.rmdir,
# os.rename, os.replace, shutil.rmtree, shutil.move) are blocked outright
# everywhere rather than jailed -- the sandbox directory is discarded
# after every run, so agent code has no legitimate need to delete or
# relocate anything, and a containment check on a delete is one TOCTOU
# race away from being a delete-anything primitive anyway.
import builtins as _builtins_gate
import io as _io_gate
import os as _fs_os_gate
import shutil as _shutil_gate
import sys as _sys_gate

try:
    import _io as _c_io_gate
except ImportError:
    _c_io_gate = None

_SANDBOX_ROOT_GATE = _fs_os_gate.path.realpath(_fs_os_gate.getcwd())
_SAFE_READ_ROOT_GATE = _fs_os_gate.path.realpath({safe_read_root!r})
try:
    import site as _site_gate
    _site_dirs = list(getattr(_site_gate, "getsitepackages", lambda: [])())
    _user_site = getattr(_site_gate, "getusersitepackages", lambda: None)()
    if _user_site:
        _site_dirs.append(_user_site)
except Exception:
    _site_dirs = []

_PYTHON_LIB_ROOTS_GATE = tuple(
    _fs_os_gate.path.realpath(p)
    for p in dict.fromkeys(
        _site_dirs
        + [
            getattr(_sys_gate, "prefix", ""),
            getattr(_sys_gate, "base_prefix", ""),
            getattr(_sys_gate, "exec_prefix", ""),
            getattr(_sys_gate, "base_exec_prefix", ""),
        ]
    )
    if p
)

def _in_root(target, root):
    nt = _fs_os_gate.path.normcase(target)
    nr = _fs_os_gate.path.normcase(root)
    return nt == nr or nt.startswith(nr + _fs_os_gate.sep)

def _secure_path_check(path, write=False, allow_stdlib=False, *_a, **_kw):
    if isinstance(path, int):
        return
    try:
        raw = path if not hasattr(path, "__fspath__") else _fs_os_gate.fspath(path)
        if isinstance(raw, bytes):
            raw = _fs_os_gate.fsdecode(raw)
        target = _fs_os_gate.path.realpath(raw)
    except Exception:
        raise PermissionError(
            "Project Hive Security Protocol Violation: "
            "could not resolve path for containment check."
        )
    if _in_root(target, _SANDBOX_ROOT_GATE):
        return
    if not write and _in_root(target, _SAFE_READ_ROOT_GATE):
        return
    if not write and allow_stdlib and any(_in_root(target, r) for r in _PYTHON_LIB_ROOTS_GATE):
        return
    raise PermissionError(
        "Project Hive Security Protocol Violation: "
        "file access outside the sandbox working directory is "
        "strictly prohibited in this agent context."
    )

_real_open_gate = _builtins_gate.open

def _secure_open_block(path, mode="r", *args, **kwargs):
    _wr = ("w" in mode or "a" in mode or "+" in mode or "x" in mode)
    _secure_path_check(path, write=_wr, allow_stdlib=not _wr)
    return _real_open_gate(path, mode, *args, **kwargs)

_builtins_gate.open = _secure_open_block
_io_gate.open = _secure_open_block
if _c_io_gate is not None:
    _c_io_gate.open = _secure_open_block

if hasattr(_io_gate, "FileIO"):
    _RealFileIO = _io_gate.FileIO
    class _GatedFileIO(_RealFileIO):
        def __init__(self, file, mode="r", closefd=True, opener=None):
            _wr = ("w" in mode or "a" in mode or "+" in mode or "x" in mode)
            _secure_path_check(file, write=_wr, allow_stdlib=not _wr)
            super().__init__(file, mode=mode, closefd=closefd, opener=opener)
    _io_gate.FileIO = _GatedFileIO
    if _c_io_gate is not None:
        _c_io_gate.FileIO = _GatedFileIO

_real_os_open_gate = _fs_os_gate.open
_WRITE_FLAGS_GATE = (
    _fs_os_gate.O_WRONLY | _fs_os_gate.O_RDWR | _fs_os_gate.O_CREAT
    | _fs_os_gate.O_APPEND | _fs_os_gate.O_TRUNC
)

def _secure_os_open_block(path, flags, *args, **kwargs):
    if kwargs.get("dir_fd") is not None:
        raise PermissionError("Project Hive Security Protocol Violation: dir_fd is prohibited.")
    _wr = bool(flags & _WRITE_FLAGS_GATE)
    _secure_path_check(path, write=_wr, allow_stdlib=not _wr)
    return _real_os_open_gate(path, flags, *args, **kwargs)

_fs_os_gate.open = _secure_os_open_block

def _make_dir_gate(real_fn):
    def _gated(path="."):
        if isinstance(path, int):
            raise PermissionError("Project Hive Security Protocol Violation: fd listing prohibited.")
        _secure_path_check(path, write=False, allow_stdlib=True)
        return real_fn(path)
    return _gated

_real_listdir_gate = _fs_os_gate.listdir
_secure_listdir_block = _make_dir_gate(_real_listdir_gate)
_fs_os_gate.listdir = _secure_listdir_block
_real_scandir_gate = _fs_os_gate.scandir
_secure_scandir_block = _make_dir_gate(_real_scandir_gate)
_fs_os_gate.scandir = _secure_scandir_block

def _secure_destructive_block(*args, **kwargs):
    raise PermissionError(
        "Project Hive Security Protocol Violation: "
        "deleting, renaming, linking, or changing metadata on files is prohibited in "
        "this agent context."
    )

for _attr in ("remove", "unlink", "rmdir", "rename", "replace", "link", "symlink",
              "truncate", "chmod", "utime", "chown"):
    if hasattr(_fs_os_gate, _attr):
        setattr(_fs_os_gate, _attr, _secure_destructive_block)
_shutil_gate.rmtree = _secure_destructive_block
_shutil_gate.move = _secure_destructive_block

for _os_impl_name in ("nt", "posix"):
    _os_impl = _sys_gate.modules.get(_os_impl_name)
    if _os_impl is not None:
        _os_impl.open = _secure_os_open_block
        if hasattr(_os_impl, "listdir"):
            _os_impl.listdir = _secure_listdir_block
        if hasattr(_os_impl, "scandir"):
            _os_impl.scandir = _secure_scandir_block
        for _attr in ("remove", "unlink", "rmdir", "rename", "replace", "link", "symlink",
                      "truncate", "chmod", "utime", "chown", "system", "popen", "fork",
                      "execv", "execve", "spawnv", "spawnve", "posix_spawn", "startfile"):
            if hasattr(_os_impl, _attr):
                setattr(_os_impl, _attr, _secure_destructive_block)

_BLOCKED_AUDIT_EVENTS = frozenset({{
    "subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn", "os.fork", "os.exec",
    "os.startfile", "os.utime", "os.chown",
    "ctypes.dlopen", "ctypes.dlsym",
    "socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind",
    "socket.getaddrinfo", "socket.getnameinfo", "socket.gethostbyname",
    "socket.gethostbyname_ex", "socket.gethostbyaddr", "socket.socketpair",
    "socket.sethostname",
    "os.remove", "os.unlink", "os.rmdir", "os.rename", "os.truncate", "os.chmod",
    "os.link", "os.symlink",
}})

def _hive_audit_hook(event, args):
    if event in _BLOCKED_AUDIT_EVENTS:
        raise PermissionError(f"Project Hive Security Protocol Violation: audit blocked '{{event}}'")
    if event == "os.mkdir" and args:
        _secure_path_check(args[0], write=True, allow_stdlib=False)
    elif event == "open" and args:
        _p = args[0]
        _m = str(args[1] or "r") if len(args) > 1 and args[1] is not None else ""
        _fl = int(args[2]) if len(args) > 2 and isinstance(args[2], int) else 0
        _wr = ("w" in _m or "a" in _m or "+" in _m or "x" in _m or bool(_fl & _WRITE_FLAGS_GATE))
        _secure_path_check(_p, write=_wr, allow_stdlib=not _wr)

_sys_gate.addaudithook(_hive_audit_hook)
"""

    MODULE_GATING_PREAMBLE = """
# ── Reload guard (T12) ───────────────────────────────────────────────────
# importlib.reload re-executes a module body, so a single reload(socket)
# would restore the real connect/getaddrinfo/DNS functions and undo the
# entire network gate above (same for the process gate's subprocess/os
# patches). Agent code must not be able to restore patched modules, so
# reload is replaced with a hard block. Plain imports are NOT a vector:
# modules already in sys.modules are returned without re-executing their
# body, so import cannot undo a patch -- only reload can.
#
# RESIDUAL VECTORS (deliberately out of scope, keep scope = reload only):
# deleting sys.modules entries and re-importing, or calling
# importlib._bootstrap._exec directly, reach the same reload machinery
# without going through importlib.reload. Those are handled by the
# OS-level backend (Phase F) -- the in-process gate cannot pin module
# state against every interpreter-internal entrypoint.
import importlib as _importlib_gate

def _secure_reload_block(*args, **kwargs):
    raise PermissionError(
        "Project Hive Security Protocol Violation: "
        "importlib.reload is prohibited in this agent context "
        "(reloading would restore modules patched by the security gate)."
    )

_importlib_gate.reload = _secure_reload_block
"""

    # T18: resource limits applied to EVERY domain, not just Data
    # Engineering. See assemble_script for placement rationale (runs
    # after the domain preamble, right before agent code).
    RLIMIT_PREAMBLE = """
# ── Resource limits (T18): every domain ─────────────────────────────────
# The 1 GB RLIMIT_AS cap used to live only in the Data Engineering
# preamble; it now applies to every domain so a memory bomb (list-append
# loop, unbounded dataframe build, ...) dies with a fast MemoryError
# instead of OOM-killing the host. RLIMIT_CPU is a kernel-enforced
# backstop at 2x the effective wall-clock timeout: a CPU-bound script
# that ignores the timeout path's SIGTERM is terminated by the kernel
# regardless of what the parent process does. Both limits set hard ==
# soft so sandbox code cannot raise its own soft limit back up --
# setrlimit lets a process raise soft up to hard, so hard == soft closes
# that self-raise bypass. POSIX-only: the resource module does not exist
# on Windows, so the whole block is a guarded no-op there.
try:
    import resource as _resource_gate
    _resource_gate.setrlimit(_resource_gate.RLIMIT_AS, ({rlimit_as}, {rlimit_as}))
    _resource_gate.setrlimit(_resource_gate.RLIMIT_CPU, ({cpu_limit}, {cpu_limit}))
except Exception:
    pass
"""

    DOMAIN_PREAMBLES = {

        # ── Theoretical Mathematics (1.5) ───────────────────────────────────────
        "Theoretical Mathematics": """
from decimal import Decimal, getcontext
getcontext().prec = 50
""",

        # ── Finance & Quantitative Analysis (1.25) ──────────────────────────────
        "Finance & Quantitative Analysis": """
from decimal import Decimal, getcontext
getcontext().prec = 28
""",

        # ── Aerospace & Automation (1.45) ───────────────────────────────────────
        # FIX: wrapped the numpy import so a host without numpy installed
        # fails inside a guarded try/except rather than raising an
        # ImportError that TracebackSummarizer would misattribute to the
        # agent's own code as the crash site.
        "Aerospace & Automation": """
import warnings
try:
    import numpy as np
    warnings.filterwarnings('error', category=RuntimeWarning)
    np.seterr(all='raise')
except ImportError:
    pass
""",

        # ── Electrical & Computer Engineering (1.4) ─────────────────────────────
        "Electrical & Computer Engineering": """
import warnings
try:
    import numpy as np
    np.seterr(all='raise')
    try:
        _ComplexWarning = np.exceptions.ComplexWarning  # numpy >= 2.0
    except AttributeError:
        _ComplexWarning = np.ComplexWarning              # numpy < 2.0
    warnings.filterwarnings('error', category=_ComplexWarning)
except ImportError:
    pass
""",

        # ── Mechanical Engineering (1.3) ────────────────────────────────────────
        "Mechanical Engineering": """
import warnings
try:
    import numpy as np
    np.seterr(over='raise', invalid='raise')
    warnings.filterwarnings('error', category=RuntimeWarning)
except ImportError:
    pass
""",

        # ── Chemical Engineering & Materials (1.3) ──────────────────────────────
        "Chemical Engineering & Materials": """
from decimal import Decimal, getcontext
getcontext().prec = 28
try:
    import numpy as np
    np.seterr(divide='raise', invalid='raise')
except ImportError:
    pass
""",

        # ── Biomedical & Life Sciences (1.2) ────────────────────────────────────
        "Biomedical & Life Sciences": """
import random as random

_HIVE_SEED = __HIVE_SCRIPT_SEED__
random.seed(_HIVE_SEED)
print(f"[HIVE_RNG_SEED]={_HIVE_SEED}")
try:
    import numpy as np
    np.random.seed(_HIVE_SEED)
    np.seterr(invalid='warn')
except ImportError:
    pass
""",

        # ── Data Engineering (1.15) ─────────────────────────────────────────────
        # NOTE: the RLIMIT_AS / RLIMIT_CPU resource limits that used to
        # live here moved to the common RLIMIT_PREAMBLE (T18) so every
        # domain gets the same 1 GB address-space cap and CPU-time
        # backstop. The `import resource` line was POSIX-only too, so on
        # Windows this preamble used to crash the sandbox outright -- the
        # guarded common preamble fixes that as a side effect.
        "Data Engineering": """
import warnings
try:
    import pandas as _pd
    warnings.filterwarnings('error', category=_pd.errors.PerformanceWarning)
except Exception:
    pass
""",

        # Computer Science, Software Engineering, Legal, Professional Communications,
        # and General Discourse intentionally have no numerical preamble — only timeout
        # scaling (CS) or domain-level tool blocks (Legal) apply.
    }

    @staticmethod
    def _rng_preamble(code: str) -> str:
        """Seeds every random source the script can draw on, from the script's
        own text: the same script gives the same output in every run, so a
        colony replays from its seed. Libraries are imported only when the
        script names them; no name is left behind."""
        seed = script_seed(code)
        lines = ["def _hive_seed_rngs():", "    import random", f"    random.seed({seed})"]
        if re.search(r"\b(?:numpy|np|scipy|pandas|pd|sklearn|statsmodels|networkx)\b", code):
            lines += [
                "    try:",
                "        import numpy.random as _r",
                f"        _r.seed({seed})",
                "        _rng = _r.default_rng",
                f"        _r.default_rng = lambda seed=None: _rng({seed} if seed is None else seed)",
                "    except Exception:",
                "        pass",
            ]
        if re.search(r"\bsympy\b", code):
            lines += [
                "    try:",
                "        import sympy.core.random as _s",
                f"        _s.seed({seed})",
                "    except Exception:",
                "        pass",
            ]
        return "\n".join(lines + ["_hive_seed_rngs()", "del _hive_seed_rngs"])

    @classmethod
    def assemble_script(
        cls,
        original_code: str,
        domain: str,
        effective_timeout: int = 60,
    ) -> Tuple[str, int]:
        """Assembles safety preambles, network blocks, and the original run script."""
        gate_body = "\n".join([
            cls.NETWORK_GATING_PREAMBLE,
            cls.PROCESS_GATING_PREAMBLE,
            cls.FILE_GATING_PREAMBLE.format(safe_read_root=SAFE_READ_ROOT),
            cls.MODULE_GATING_PREAMBLE,
        ])
        indented_gates = "\n".join(
            f"    {ln}" if ln.strip() else "" for ln in gate_body.splitlines()
        )
        closure_block = (
            "def _hive_install_sandbox_gates():\n"
            + indented_gates
            + "\n_hive_install_sandbox_gates()\n"
            + "del _hive_install_sandbox_gates\n"
        )

        assembled_parts = [closure_block]
        norm_domain = _normalize_domain(domain)
        if norm_domain in cls.DOMAIN_PREAMBLES:
            assembled_parts.append(cls.DOMAIN_PREAMBLES[norm_domain].replace(
                "__HIVE_SCRIPT_SEED__", str(script_seed(original_code))))
        assembled_parts.append(cls._rng_preamble(original_code))

        assembled_parts.append(
            cls.RLIMIT_PREAMBLE.format(
                rlimit_as=1 * 1024 ** 3,
                cpu_limit=2 * max(effective_timeout, 1),
            )
        )

        preamble = "\n".join(assembled_parts)
        assembled_parts.append(original_code)
        # +1: the join inserts one more newline between the preamble and the
        # agent's code, so its first line sits at preamble_line_count + 1.
        preamble_line_count = preamble.count("\n") + 1
        return "\n".join(assembled_parts), preamble_line_count


# Explicit allowlist of agent-callable tools. FIX: list_tools() used to
# derive this via dir(cls) -- any future public staticmethod added to
# ToolRegistry (a helper, a refactor artifact) would silently become
# agent-callable with zero review. Both list_tools() and execute()'s
# dispatch gate now read from this single source of truth instead.
TOOL_ALLOWLIST = ("run_code", "safe_read_file", "write_file", "verify_math", "query_dataframe")

# PATCH 50: the tools actually offered to agents (list_tools()). The other
# three stay in TOOL_ALLOWLIST so execute() still dispatches them for tests and
# direct callers, but no agent is offered a tool that can only fail: nothing
# ever populates SAFE_READ_ROOT (safe_read_file/query_dataframe), nothing ever
# reads SAFE_WRITE_ROOT (write_file), and run_code's sandbox sees neither.
ADVERTISED_TOOLS = ("run_code", "verify_math")

# Handler parameters the orchestrator injects with trusted values and that an
# agent may never set for itself. See ToolRegistry.execute().
INJECTED_PARAMS = frozenset({"domain", "agent_id"})


def _bound_names(tree) -> Optional[set]:
    """Every name `tree` binds anywhere, or None with a star import (then
    nothing can be called undefined)."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.name == "*":
                    return None
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
    return names


def check_script(code: str, domain: Any = None) -> Tuple[str, Optional[str]]:
    """(code, problem) before a run_code script is run. `problem` names a
    syntax error, or a name used but never defined (allowing for what the
    domain's preamble imports), else None. `code` comes back changed only
    when it did not parse and replacing the typographic minus sign made it."""
    def _parse(src):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(src)

    try:
        try:
            tree = _parse(code)
        except SyntaxError:
            repaired = code.replace("\u2212", "-")
            if repaired == code:
                raise
            tree = _parse(repaired)
            code = repaired
    except SyntaxError as e:
        return code, f"{type(e).__name__} on line {e.lineno}: {e.msg}."
    except (ValueError, RecursionError, MemoryError):
        return code, None   # not something this check can judge: let it run
    bound = _bound_names(tree)
    if bound is None:
        return code, None
    preamble = CodeSandboxManager.DOMAIN_PREAMBLES.get(_normalize_domain(domain), "") if domain else ""
    known = bound | (_bound_names(_parse(preamble)) or set()) | set(dir(builtins)) | {"__file__"}
    if known & {"globals", "locals", "exec", "eval"} & {
            n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}:
        return code, None   # may define names at run time
    missing = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in known:
            missing[n.id] = min(n.lineno, missing.get(n.id, n.lineno))
    if missing:
        listed = ", ".join(f"{k!r} (line {v})" for k, v in sorted(missing.items(), key=lambda kv: kv[1])[:4])
        return code, f"these names are used but never defined or imported: {listed}."
    return code, None


class ToolRegistry:
    """
    Highly secure, concurrency-limited Tool interface for Project Hive.
    All operations are routed through the global execution semaphore.
    """

    @classmethod
    def list_tools(cls) -> list:
        # PATCH 50: advertise only the tools that can do useful work.
        return list(ADVERTISED_TOOLS)

    @staticmethod
    def execute(tool_name: str, args: Dict[str, Any], domain: str = "General Discourse", agent_id: str = None) -> Dict[str, Any]:
        if not isinstance(tool_name, str) or not tool_name.strip():
            return {
                "status": "error",
                "message": f"Invalid tool_name: expected non-empty string, got {type(tool_name).__name__}.",
            }
        if domain is not None and not isinstance(domain, str):
            return {
                "status": "error",
                "message": f"Invalid domain: expected string, got {type(domain).__name__}.",
            }
        norm_domain = _normalize_domain(domain)

        normalized_tool_name = normalize_identifier(tool_name, TOOL_ALLOWLIST, cutoff=0.75)
        if normalized_tool_name:
            tool_name = normalized_tool_name

        blocked = BLOCKED_TOOLS_BY_DOMAIN.get(norm_domain, set())
        if tool_name in blocked:
            return {
                "status": "error",
                "message": (
                    f"Tool '{tool_name}' is not permitted in domain '{domain}' "
                    f"for compliance and security reasons."
                ),
            }

        acquired = tool_semaphore.acquire(timeout=10.0)
        if not acquired:
            return {
                "status": "error",
                "message": (
                    "Resource Busy: Tool execution queue timed out waiting "
                    "for an operating system thread slot."
                ),
            }

        logger.info(f"Concurrently executing tool '{tool_name}' for domain '{norm_domain}'.")
        try:
            if tool_name not in TOOL_ALLOWLIST:
                folded_allowlist = {t.casefold(): t for t in ADVERTISED_TOOLS}
                nearest = difflib.get_close_matches(
                    str(tool_name).casefold(), list(folded_allowlist.keys()), n=1, cutoff=0.0
                )
                hint = f" Did you mean '{folded_allowlist[nearest[0]]}'?" if nearest else ""
                return {
                    "status": "error",
                    "message": (
                        f"Tool '{tool_name}' not found. Available tools: "
                        f"{', '.join(ADVERTISED_TOOLS)}.{hint}"
                    ),
                }

            if not isinstance(args, dict):
                return {
                    "status": "error",
                    "message": (
                        f"Tool '{tool_name}' expected its arguments as a dict, "
                        f"got {type(args).__name__}."
                    ),
                }

            handler = getattr(ToolRegistry, tool_name)
            args = dict(args)

            sig = inspect.signature(handler)
            allowed_params = set(sig.parameters)
            agent_settable = allowed_params - INJECTED_PARAMS
            unknown_keys = set(args) - allowed_params
            if unknown_keys:
                return {
                    "status": "error",
                    "message": (
                        f"Tool '{tool_name}' does not accept argument(s): "
                        f"{', '.join(sorted(unknown_keys))}. Valid arguments: "
                        f"{', '.join(sorted(agent_settable))}."
                    ),
                }

            missing = [
                p_name for p_name, p in sig.parameters.items()
                if p_name not in INJECTED_PARAMS
                and p.default is inspect.Parameter.empty
                and p_name not in args
            ]
            if missing:
                return {
                    "status": "error",
                    "message": (
                        f"Tool '{tool_name}' missing required argument(s): "
                        f"{', '.join(sorted(missing))}. Valid arguments: "
                        f"{', '.join(sorted(agent_settable))}."
                    ),
                }

            # Force-set every injected parameter this handler accepts.
            # Previously this was a hardcoded `if tool_name == "run_code" /
            # elif verify_math / elif query_dataframe` chain -- a new tool
            # taking `domain` would have silently run with the default
            # "General Discourse" until someone remembered to extend the
            # chain. Driving it off the signature keeps it in sync by
            # construction. An agent that supplied one of these itself has
            # it discarded, and the attempt logged: for agent_id that's an
            # impersonation attempt (it namespaces write_file's output),
            # for domain an attempt to escape its own domain's policy.
            trusted_values = {"domain": domain, "agent_id": agent_id}
            for param in sorted(INJECTED_PARAMS & allowed_params):
                if param in args:
                    logger.warning(
                        f"Agent '{agent_id}' supplied its own '{param}' "
                        f"({args[param]!r}) in the arguments to tool "
                        f"'{tool_name}'; ignoring it in favor of the trusted "
                        f"value {trusted_values[param]!r}."
                    )
                args[param] = trusted_values[param]

            result = handler(**args)
            return result
        except Exception as e:
            error_trace = traceback.format_exc()
            logger.error(f"Fatal crash inside tool suite router: {error_trace}")
            return {"status": "error", "message": f"Tool execution crashed: {str(e)}"}
        finally:
            tool_semaphore.release()

    @staticmethod
    def _extract_rng_seed(stdout: str) -> Tuple[str, Union[int, None]]:
        marker = "[HIVE_RNG_SEED]="
        if marker not in stdout:
            return stdout, None

        kept_lines = []
        seed_value = None
        for line in stdout.split("\n"):
            if line.startswith(marker):
                try:
                    seed_value = int(line[len(marker):].strip())
                except ValueError:
                    pass
            else:
                kept_lines.append(line)

        cleaned = "\n".join(kept_lines)
        if cleaned.startswith("\n"):
            cleaned = cleaned[1:]
        return cleaned, seed_value

    @staticmethod
    def _win32_kernel32():
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        if not getattr(k32, "_hive_configured", False):
            k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
            k32.Process32FirstW.restype = wintypes.BOOL
            k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
            k32.Process32NextW.restype = wintypes.BOOL
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k32.TerminateJobObject.restype = wintypes.BOOL
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            k32.TerminateProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            k32._hive_configured = True
        return k32

    @staticmethod
    def _win32_descendant_pids(root_pid: int) -> list:
        """Walk Win32 process snapshot and return descendant PIDs in children-first order."""
        import ctypes
        from ctypes import wintypes

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = ToolRegistry._win32_kernel32()
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
        if snap == wintypes.HANDLE(-1).value or not snap:
            return []
        children_map = {}
        try:
            pe = _PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = k32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                children_map.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                ok = k32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            k32.CloseHandle(snap)

        order = []
        stack = list(children_map.get(int(root_pid), ()))
        seen = {int(root_pid)}
        while stack:
            pid = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            order.append(pid)
            stack.extend(children_map.get(pid, ()))
        return list(reversed(order))

    @staticmethod
    def _win32_attach_job(process) -> None:
        """Attach a Win32 Job Object with KILL_ON_JOB_CLOSE so child trees die together."""
        import ctypes
        from ctypes import wintypes

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        try:
            k32 = ToolRegistry._win32_kernel32()
            job = k32.CreateJobObjectW(None, None)
            if not job:
                return
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if ok and k32.AssignProcessToJobObject(job, int(process._handle)):
                process._hive_job_handle = job
            else:
                k32.CloseHandle(job)
        except Exception:
            pass

    @staticmethod
    def _stop_sandbox_process(process, force: bool = False) -> None:
        """Stop a sandboxed subprocess tree cleanly on POSIX and Windows."""
        if hasattr(os, "killpg") and hasattr(os, "getpgid"):
            try:
                os.killpg(
                    os.getpgid(process.pid),
                    signal.SIGKILL if force else signal.SIGTERM,
                )
            except OSError:
                pass
        elif sys.platform == "win32":
            k32 = ToolRegistry._win32_kernel32()
            job = getattr(process, "_hive_job_handle", None)
            terminated_job = False
            if job:
                try:
                    terminated_job = bool(k32.TerminateJobObject(job, 1))
                    k32.CloseHandle(job)
                except Exception:
                    pass
                process._hive_job_handle = None
            if terminated_job and process.poll() is not None:
                return

            descendants = []
            try:
                descendants = ToolRegistry._win32_descendant_pids(process.pid)
            except Exception:
                pass

            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=(
                        subprocess.CREATE_NO_WINDOW
                        if hasattr(subprocess, "CREATE_NO_WINDOW")
                        else 0
                    ),
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

            try:
                for pid in descendants:
                    h = k32.OpenProcess(0x0001, False, int(pid))  # PROCESS_TERMINATE
                    if h:
                        try:
                            k32.TerminateProcess(h, 1)
                        finally:
                            k32.CloseHandle(h)
            except Exception:
                pass

            try:
                if process.poll() is None:
                    process.kill()
            except OSError:
                pass
        elif force:
            process.kill()
        else:
            process.terminate()

    @staticmethod
    def _reap_sandbox_process(process) -> None:
        """Bounded reap so a stopped sandbox cannot zombie or linger."""
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            ToolRegistry._stop_sandbox_process(process, force=True)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass

    @staticmethod
    def run_code(
        code_string: str,
        domain: str = "General Discourse",
        timeout: int = 15,
    ) -> Dict[str, Any]:
        """Runs the python script inside an isolated temp sandbox directory."""
        norm_domain = _normalize_domain(domain)
        if "run_code" in BLOCKED_TOOLS_BY_DOMAIN.get(norm_domain, set()):
            return {
                "status": "error",
                "message": (
                    f"Tool 'run_code' is not permitted in domain '{domain}' "
                    f"for compliance and security reasons."
                ),
            }

        try:
            timeout = _validate_int_arg(
                "timeout", timeout, 1, MAX_BASE_TIMEOUT, 15
            )
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        scale = DOMAIN_TIMEOUT_SCALE.get(norm_domain, 1.0)
        effective_timeout = int(timeout * scale)

        sanitized_script, preamble_line_count = CodeSandboxManager.assemble_script(
            code_string, norm_domain, effective_timeout
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_sandbox_dir:
            fixture_root = SANDBOX_FIXTURE_ROOT
            if fixture_root and os.path.isdir(fixture_root):
                for walk_root, dirnames, filenames in os.walk(fixture_root):
                    dirnames[:] = [
                        d for d in dirnames
                        if not os.path.islink(os.path.join(walk_root, d)) and d != "artifacts"
                    ]
                    rel_dir = os.path.relpath(walk_root, fixture_root)
                    for fname in filenames:
                        src_f = os.path.join(walk_root, fname)
                        if os.path.islink(src_f):
                            continue
                        dst_dir = (
                            temp_sandbox_dir if rel_dir == "."
                            else os.path.join(temp_sandbox_dir, rel_dir)
                        )
                        os.makedirs(dst_dir, exist_ok=True)
                        shutil.copy2(src_f, os.path.join(dst_dir, fname))

            temp_file_path = os.path.join(temp_sandbox_dir, "sandbox_executor.py")

            with open(temp_file_path, "w", encoding="utf-8") as f:
                f.write(sanitized_script)

            run_env = dict(SANDBOX_ENV)
            run_env["TEMP"] = temp_sandbox_dir
            run_env["TMP"] = temp_sandbox_dir
            run_env["TMPDIR"] = temp_sandbox_dir
            run_env["OPENBLAS_NUM_THREADS"] = "1"
            run_env["OMP_NUM_THREADS"] = "1"
            run_env["MKL_NUM_THREADS"] = "1"
            run_env["NUMEXPR_NUM_THREADS"] = "1"

            popen_kwargs: Dict[str, Any] = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "cwd": temp_sandbox_dir,
                "env": run_env,
            }
            if sys.platform != "win32":
                popen_kwargs["start_new_session"] = True
            elif hasattr(subprocess, "CREATE_NO_WINDOW"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            try:
                process = subprocess.Popen(
                    [sys.executable, temp_file_path],
                    **popen_kwargs,
                )
            except Exception as e:
                return {
                    "status": "error",
                    "reason": "runtime_exception",
                    "message": f"Sandbox failed to execute: {str(e)}",
                }

            if sys.platform == "win32":
                ToolRegistry._win32_attach_job(process)

            overflow_event = threading.Event()
            stdout_chunks: list = []
            stderr_chunks: list = []
            stdout_counter = [0]
            stderr_counter = [0]

            def _read_stream(stream, sink, counter, lock):
                try:
                    while True:
                        chunk = stream.read(65536)
                        if not chunk:
                            break
                        with lock:
                            counter[0] += len(chunk)
                            sink.append(chunk)
                            if counter[0] > MAX_CAPTURE_BYTES:
                                overflow_event.set()
                                break
                except Exception:
                    pass

            stdout_lock = threading.Lock()
            stderr_lock = threading.Lock()
            t_out = threading.Thread(
                target=_read_stream,
                args=(process.stdout, stdout_chunks, stdout_counter, stdout_lock),
                daemon=True,
            )
            t_err = threading.Thread(
                target=_read_stream,
                args=(process.stderr, stderr_chunks, stderr_counter, stderr_lock),
                daemon=True,
            )
            t_out.start()
            t_err.start()

            timed_out = False
            try:
                deadline = time.monotonic() + effective_timeout
                while process.poll() is None:
                    if overflow_event.is_set():
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    time.sleep(0.05)

                if process.poll() is None:
                    ToolRegistry._stop_sandbox_process(
                        process, force=overflow_event.is_set()
                    )
                    ToolRegistry._reap_sandbox_process(process)
                else:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        ToolRegistry._stop_sandbox_process(process, force=True)
                        ToolRegistry._reap_sandbox_process(process)
            finally:
                t_out.join(timeout=5)
                t_err.join(timeout=5)
                for pipe in (process.stdout, process.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                job = getattr(process, "_hive_job_handle", None)
                if job:
                    try:
                        ToolRegistry._win32_kernel32().CloseHandle(job)
                    except Exception:
                        pass
                    process._hive_job_handle = None

            if overflow_event.is_set():
                return {
                    "status": "error",
                    "reason": "output_overflow",
                    "message": (
                        f"Output Overflow: sandbox output exceeded the "
                        f"{MAX_CAPTURE_BYTES} byte per-stream capture cap "
                        f"({'stdout' if stdout_counter[0] > MAX_CAPTURE_BYTES else 'stderr'}). The process "
                        f"was killed; overflowed output was discarded."
                    ),
                }

            if timed_out:
                return {
                    "status": "error",
                    "reason": "timeout",
                    "message": (
                        f"Execution Timed Out: Script exceeded allocated run boundary "
                        f"of {effective_timeout} seconds (base={timeout}s, "
                        f"domain_scale={scale}x, domain='{domain}')."
                    ),
                }

            # errors='replace' instead of subprocess text-mode strict
            # decoding: a non-UTF8 byte in output used to raise
            # UnicodeDecodeError inside communicate() and surface as a
            # confusing "runtime_exception".
            stdout = _without_run_details(
                b"".join(stdout_chunks).decode("utf-8", errors="replace"), temp_sandbox_dir)
            stderr = _without_run_details(
                b"".join(stderr_chunks).decode("utf-8", errors="replace"), temp_sandbox_dir)

            if process.returncode == 0:
                clean_stdout, rng_seed = ToolRegistry._extract_rng_seed(stdout)
                payload = {"status": "success", "data": clean_stdout}
                if rng_seed is not None:
                    payload["rng_seed"] = rng_seed
                return payload
            else:
                condensed_error = TracebackSummarizer.summarize(
                    stderr, line_offset=preamble_line_count
                )
                return {
                    "status": "error",
                    "reason": "script_crash",
                    "message": condensed_error,
                }

    @staticmethod
    def safe_read_file(filepath: str, max_bytes: int = 10_000) -> Dict[str, Any]:
        """
        Reads files safely with structured truncation notices to avoid context blowing
        (Edge Case 6). Ensures the Judge and memory store are alerted of incomplete
        profiles.

        FIX (path jailing): previously took filepath as-is with NO
        containment at all -- write_file was already jailed to
        SAFE_WRITE_ROOT via basename+fixed-root, but this had no equivalent,
        meaning an agent could read arbitrary host files (/etc/passwd, SSH
        keys, environment files, anything the host process can see). Given
        the model has already been shown to garble JSON keys and hallucinate
        tool names/args under stress, unrestricted read access is a real
        gap, not just a hypothetical one. Now resolves the real path and
        rejects anything outside SAFE_READ_ROOT.

        FIX (max_bytes clamp): max_bytes used to flow straight into
        f.read(max_bytes) with zero validation. f.read(-1) reads the ENTIRE
        file, silently bypassing the truncation cap -- so a single crafted
        argument turned this "safe" reader into an unbounded context dump.
        max_bytes is now coerced and range-checked via _validate_int_arg to
        [1, SAFE_READ_MAX_BYTES]; negative or absurd values are rejected as
        tool errors instead of being honored.

        NOTE: this narrows what safe_read_file can see to SAFE_READ_ROOT --
        if agents legitimately need to read files they didn't write
        themselves (e.g. user-uploaded inputs), those files need to be
        copied into SAFE_READ_ROOT by the surrounding system before an
        agent can safe_read_file them. That's a deliberate tradeoff:
        containment over convenience.
        """
        try:
            max_bytes = _validate_int_arg(
                "max_bytes", max_bytes, 1, SAFE_READ_MAX_BYTES, 10_000
            )
            resolved = _assert_within_root(filepath, SAFE_READ_ROOT)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        if not os.path.exists(resolved):
            return {
                "status": "error",
                "message": f"Target file '{filepath}' does not exist on disk.",
            }
        if not os.path.isfile(resolved):
            return {
                "status": "error",
                "message": f"Read rejected: '{filepath}' is not a regular file.",
            }

        try:
            file_size = os.path.getsize(resolved)
            with open(resolved, "rb") as f:
                raw = f.read(max_bytes)
            content = raw.decode("utf-8", errors="ignore")

            if file_size > max_bytes:
                return {
                    "status": "partial_data",
                    "reason": "truncated",
                    "message": (
                        f"File exceeded buffer ceiling. Displaying top {max_bytes} bytes. "
                        "Downstream verification required."
                    ),
                    "total_bytes": file_size,
                    "read_bytes": len(raw),
                    "data": content,
                }

            return {"status": "success", "total_bytes": file_size, "data": content}
        except Exception as e:
            return {"status": "error", "message": f"IO Error reading target path: {str(e)}"}

    _WINDOWS_RESERVED_DEVICES = frozenset({
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    })

    @staticmethod
    def write_file(filepath: str, content: str, agent_id: str = None) -> Dict[str, Any]:
        """
        Safe file-writer, jailed to SAFE_WRITE_ROOT with a size cap.

        FIX (collision bug): basename-stripping filepath and writing every
        agent's output under the same flat SAFE_WRITE_ROOT means two
        different agents writing a generically-named file (e.g.
        "output.txt" -- very likely given how generic subtask prompts tend
        to be) silently clobber each other with no per-agent/per-task
        namespacing at all. Prefixing with agent_id keeps writes isolated.

        FIX (agent_id path traversal): agent_id used to be interpolated
        straight into the output filename with zero validation. A crafted
        agent_id (e.g. "../../../etc" or "a/b") made os.path.join escape
        SAFE_WRITE_ROOT entirely or write into a nested directory,
        defeating the basename jail that only protected the filepath half
        of the call. agent_id is now strictly validated: any id containing
        os.sep, os.altsep, "..", or characters outside [A-Za-z0-9_-] is
        rejected outright, returned as an error like every other failure
        in this function. Missing or empty agent_id falls back to "anon"
        so every write stays namespaced.

        FIX (agent_id impersonation): agent_id is no longer trusted from
        the tool call's own arguments -- ToolRegistry.execute() now force-
        overwrites it with the value derived from the requesting event's
        sender (same pattern already used for domain) before handler(**args)
        is called, so this validation only ever sees a value the caller
        couldn't have forged. It's kept here regardless, since write_file
        is also reachable directly (e.g. from tests) without going through
        execute().
        """
        if not isinstance(filepath, str) or not filepath.strip():
            return {"status": "error", "message": "Write rejected: 'filepath' must be a non-empty string."}
        if not isinstance(content, str):
            return {
                "status": "error",
                "message": (
                    f"Write rejected: 'content' must be a str, got "
                    f"{type(content).__name__}. Binary/bytes payloads are not "
                    f"supported by write_file — decode to text first."
                ),
            }

        if len(content.encode('utf-8')) > WRITE_FILE_MAX_BYTES:
            return {
                "status": "error",
                "message": (
                    f"Write rejected: content size exceeds the "
                    f"{WRITE_FILE_MAX_BYTES // 1_000_000} MB safety cap."
                ),
            }

        # agent_id lands verbatim in the output filename, so it gets the
        # full containment treatment: fall back to "anon" when absent, and
        # hard-reject anything that could escape SAFE_WRITE_ROOT (path
        # separators, "..", or any character outside [A-Za-z0-9_-]).
        if not agent_id:
            agent_id = "anon"
        elif (
            not isinstance(agent_id, str)
            or os.sep in agent_id
            or (os.altsep is not None and os.altsep in agent_id)
            or ".." in agent_id
            or not AGENT_ID_RE.fullmatch(agent_id)
        ):
            return {
                "status": "error",
                "message": (
                    f"Write rejected: invalid agent_id {agent_id!r}. "
                    f"agent_id must contain only [A-Za-z0-9_-] and must not "
                    f"contain path separators or '..'."
                ),
            }

        base_name = os.path.basename(filepath)
        base_stem = base_name.split(".", 1)[0].upper()
        if (
            base_name != base_name.strip()
            or base_name.endswith(".")
            or not re.fullmatch(r"[A-Za-z0-9._-]+", base_name)
            or base_name in (".", "..")
            or ".." in base_name
            or base_stem in ToolRegistry._WINDOWS_RESERVED_DEVICES
        ):
            return {
                "status": "error",
                "message": f"Write rejected: unsafe filename {base_name!r}.",
            }

        normalized_filename = f"{agent_id}_{base_name}"
        safe_path = os.path.join(SAFE_WRITE_ROOT, normalized_filename)

        if os.path.islink(safe_path):
            return {
                "status": "error",
                "message": "Write rejected: target path is a symlink.",
            }

        try:
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            if nofollow:
                fd = os.open(safe_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
            else:
                with open(safe_path, "w", encoding="utf-8") as f:
                    f.write(content)
            return {
                "status": "success",
                "message": f"File '{normalized_filename}' written successfully.",
                "path": safe_path,
            }
        except Exception as e:
            return {"status": "error", "message": f"Failed writing to path: {str(e)}"}

    @staticmethod
    def verify_math(expression: str, mode: str = "computational", domain: str = "General Discourse") -> Dict[str, Any]:
        """Bifurcated math checking that returns structured analysis instead of
        hallucinating logic."""
        if not isinstance(expression, str) or not expression.strip():
            return {"status": "error", "message": "Mathematical evaluation fault: expression must be a non-empty string."}

        if mode == "computational":
            # PATCH 54: sympify() rejects "=", so "2+2=4" or "x**2 - 4 = 0" --
            # the most natural thing to hand a verifier -- used to fail. The
            # script now splits on one top-level "==" (else one bare "=", not
            # part of <=, >=, !=) and compares the sides: TRUE when they are
            # equal, FALSE with the difference when it is a nonzero constant,
            # otherwise the solutions. Zero or several split points keep the
            # old sympify path. Everything still runs inside the sandbox; the
            # expression is still embedded with repr().
            # PATCH 54 (review): a nonzero constant difference is classified
            # in order: a side or the gap infinite/undefined -> UNDEFINED; an
            # exact rational gap -> FALSE "by exactly" (no tolerance for exact
            # arithmetic, so 10**20+1 = 10**20 stays FALSE); otherwise (Floats
            # or irrational constants simplify() could not reduce) a 30-digit
            # check with a true 1e-9 relative tolerance (no floor), so trig
            # identities and float round-off are not called FALSE. Solutions
            # of trig equations are flagged as principal values only.
            code_string = (
                "import re\n"
                "import sympy\n"
                f"_expr = {expression!r}\n"
                "def _top_level(pos):\n"
                "    depth = 0\n"
                "    for ch in _expr[:pos]:\n"
                "        if ch in '([{':\n"
                "            depth += 1\n"
                "        elif ch in ')]}':\n"
                "            depth -= 1\n"
                "    return depth == 0\n"
                "_splits = [(m.start(), 2) for m in re.finditer(r'==', _expr) if _top_level(m.start())]\n"
                "if not _splits:\n"
                "    _splits = [(m.start(), 1) for m in re.finditer(r'(?<![<>!=])=(?!=)', _expr)\n"
                "               if _top_level(m.start())]\n"
                "if len(_splits) == 1:\n"
                "    _pos, _width = _splits[0]\n"
                "    _lhs, _rhs = _expr[:_pos], _expr[_pos + _width:]\n"
                "    _d = sympy.simplify(sympy.sympify(_lhs) - sympy.sympify(_rhs))\n"
                "    if _d == 0:\n"
                "        print('TRUE: both sides are equal')\n"
                "    elif not _d.free_symbols:\n"
                "        _msg = f'FALSE: the sides differ by {_d}'\n"
                "        try:\n"
                "            _L = sympy.sympify(_lhs).evalf(30)\n"
                "            _R = sympy.sympify(_rhs).evalf(30)\n"
                "            _n = _d.evalf(30)\n"
                "            if any(_v.is_finite is not True for _v in (_L, _R, _n)):\n"
                "                _msg = 'UNDEFINED: cannot compare -- a side is infinite or undefined'\n"
                "            elif _d.is_Rational:\n"
                "                _msg = f'FALSE: the sides differ by exactly {_d}'\n"
                "            else:\n"
                "                _tol = 1e-9 * max(abs(_L), abs(_R))\n"
                "                if _d.has(sympy.Float) and not (sympy.sympify(_lhs, evaluate=False).is_Number and sympy.sympify(_rhs, evaluate=False).is_Number):\n"
                "                    _tol = max(_tol, sympy.Float('1e-12'))\n"
                "                if abs(_n) <= _tol:\n"
                "                    _msg = ('TRUE: both sides are equal to within 1e-9 relative; '\n"
                "                            'sympy could not prove it exactly')\n"
                "                else:\n"
                "                    _msg = f'FALSE: the sides differ by {_n.evalf(6)}'\n"
                "                    if not _d.is_Number:\n"
                "                        _msg += f' (exactly {_d})'\n"
                "        except Exception:\n"
                "            pass\n"
                "        print(_msg)\n"
                "    else:\n"
                "        _sol = f'solutions: {sympy.solve(_d)}'\n"
                "        if _d.has(sympy.sin, sympy.cos, sympy.tan, sympy.sec, sympy.csc, sympy.cot):\n"
                "            _sol += ' (principal solutions only -- periodic functions have infinitely many)'\n"
                "        print(_sol)\n"
                "else:\n"
                "    _simplified = sympy.simplify(sympy.sympify(_expr))\n"
                "    print(str(_simplified))\n"
            )
            sandbox_result = ToolRegistry.run_code(code_string, domain=domain, timeout=10)
            if sandbox_result.get("status") == "success":
                return {"status": "success", "data": sandbox_result.get("data", "").strip()}
            return {
                "status": "error",
                "message": f"Mathematical evaluation fault: {sandbox_result.get('message', 'unknown error')}",
            }

        elif mode == "theoretical":
            return {
                "status": "partial_data",
                "reason": "formal_verification_unavailable",
                "message": (
                    "Theoretical statements require manual logical proof parsing "
                    "or external Lean4 bindings."
                ),
                "data": expression,
            }

        return {"status": "error", "message": f"Unknown verifier mode: {mode}"}

    @staticmethod
    def query_dataframe(
        filepath: str,
        action: str = "summary",
        query: str = "",
        domain: str = "General Discourse",
    ) -> Dict[str, Any]:
        """
        Queries tabular data files.
        Guarantees datasets never spill excessive buffers over agents.

        FIX (path jailing): filepath used to be taken as-is with zero
        containment -- only an os.path.exists() check stood between an
        agent and reading arbitrary host files. query_dataframe now
        resolves the real path and rejects anything outside SAFE_READ_ROOT
        via _assert_within_root, the same jail safe_read_file uses. The
        rejection surfaces with the identical tool-error message, so
        agents see one consistent containment contract across every read
        path.

        FIX (size gate): filepath used to flow straight into the pandas
        reader with no pre-flight size check. For .csv/.json the reader
        parses whatever the host can hand it; for .xlsx/.xls it must first
        decompress the archive into memory. A crafted or runaway file
        could therefore trigger a multi-GB parse inside the orchestrator's
        process. The raw file size is now checked via os.path.getsize
        before ANY reader is invoked, and anything over
        QUERY_FILE_MAX_BYTES is rejected outright. NOTE: this gates the
        on-disk size -- a small compressed .xlsx whose decompressed
        content explodes is only caught if the archive itself is
        oversized; a true zip-bomb guard would need zip central-directory
        inspection, which is out of scope here.

        FIX (host-eval removal, T16): the "query" action used to run
        pandas' DataFrame.query(query) directly in the HOST process.
        pandas.query evaluates its argument (numexpr or python engine),
        so a crafted query (e.g. "@__import__('os').system('...')"-style)
        executed with the host process's full privileges, outside every
        sandbox gate -- a code-execution vector with no subprocess
        boundary, the same gap verify_math used to have. The query string
        is now embedded (repr-quoted) in a sandbox script and executed in
        the same gated subprocess run_code uses (network/process/module
        gates applied), and the result comes back as a marker-prefixed
        JSON payload on stdout. The host process never evaluates the
        query string, and the subprocess only ever receives the
        already-jailed, already-size-gated resolved path -- so readers
        are only ever invoked on vetted files. The "summary" action stays
        fully in-process: it calls a pandas reader and derives
        shape/columns/types/head -- no eval anywhere in that path.
        """
        if not pd:
            return {"status": "error", "message": "Pandas is not installed on this host context."}

        try:
            resolved = _assert_within_root(filepath, SAFE_READ_ROOT)
        except ValueError as e:
            return {"status": "error", "message": str(e)}

        if not os.path.exists(resolved):
            return {"status": "error", "message": f"Data file target '{filepath}' missing."}

        # Pre-flight size gate: reject before any reader (csv/json/xlsx)
        # is invoked. os.path.getsize is the logical file size, so even a
        # sparse oversized file is caught here without pandas ever
        # touching it.
        file_size = os.path.getsize(resolved)
        if file_size > QUERY_FILE_MAX_BYTES:
            return {
                "status": "error",
                "message": (
                    f"Query rejected: data file size exceeds the "
                    f"{QUERY_FILE_MAX_BYTES // (1024 * 1024)} MB safety cap "
                    f"(actual: {file_size} bytes)."
                ),
            }

        EXT_READERS = {
            ".csv":     "pd.read_csv",
            ".parquet": "pd.read_parquet",
            ".json":    "pd.read_json",
            ".xlsx":    "pd.read_excel",
            ".xls":     "pd.read_excel",
        }

        ext = os.path.splitext(resolved)[1].lower()
        reader_call = EXT_READERS.get(ext)
        if not reader_call:
            return {
                "status": "error",
                "message": (
                    f"Unsupported file format '{ext}'. "
                    f"Accepted formats: {list(EXT_READERS.keys())}"
                ),
            }

        if action not in ("summary", "query"):
            return {"status": "error", "message": f"Unknown query task: {action}"}
        if action == "query" and (not isinstance(query, str) or not query.strip()):
            return {
                "status": "error",
                "message": "Must provide a logical pandas dataframe query string.",
            }

        marker = f"__HIVE_DF_{secrets.token_hex(8)}__:"
        if action == "summary":
            body = (
                "_payload = {\n"
                "    'shape': list(_frame.shape),\n"
                "    'columns': [str(c) for c in _frame.columns],\n"
                "    'types': {str(col): str(t) for col, t in _frame.dtypes.items()},\n"
                "    'head': json.loads(_frame.head(3).to_json(orient='records')),\n"
                "}\n"
            )
        else:
            body = (
                f"_filtered = _frame.query({query!r})\n"
                "_payload = {\n"
                "    'matched_rows': len(_filtered),\n"
                "    'head': json.loads(_filtered.head(5).to_json(orient='records')),\n"
                "}\n"
            )

        code_string = (
            "import json\n"
            "import pandas as pd\n"
            f"_frame = {reader_call}({resolved!r})\n"
            f"{body}"
            f"print({marker!r} + json.dumps(_payload))\n"
        )
        sandbox_result = ToolRegistry.run_code(code_string, domain=domain, timeout=15)
        if sandbox_result.get("status") != "success":
            err_prefix = "Pandas operation exception" if action == "summary" else "Query execution fault"
            return {
                "status": "error",
                "message": f"{err_prefix}: {sandbox_result.get('message', 'unknown error')}",
            }

        for line in sandbox_result.get("data", "").splitlines():
            if line.startswith(marker):
                try:
                    payload = json.loads(line[len(marker):].strip())
                except (json.JSONDecodeError, TypeError):
                    break
                if action == "summary":
                    payload["shape"] = tuple(payload["shape"])
                return {"status": "success", "data": payload}

        msg = (
            "Pandas summary failed to produce a decodable payload."
            if action == "summary"
            else "Query execution finished without producing a result payload."
        )
        return {"status": "error", "message": msg}