"""Run untrusted, model-written Python in an isolated subprocess.

The sandbox is used by the `run_python` harness tool. Each call:

- writes the code to a fresh temporary directory and uses it as the cwd;
- starts the current interpreter in isolated mode (`python -I`) with a minimal
  environment (no API keys or other secrets from the parent environment);
- wraps it in a macOS `sandbox-exec` profile that denies all network access,
  denies process forking, denies file writes outside the temp directory and
  denies file reads under the user's home directory and the project root
  (the Python installation and its site-packages stay readable, so stdlib,
  `math` and `numpy` imports work) and, wherever they are, under the raw
  dataset directory (`data/raw/` and `$EA_LMM_RAW_DIR`) and the split
  directory (`data/splits/`), which hold gold answers;
- enforces a wall-clock timeout and a memory limit. macOS ignores
  RLIMIT_AS/RLIMIT_DATA, so the parent polls the child's physical memory
  footprint (libproc) and kills it when the limit is crossed. The same loop
  caps the size of captured output.

Only macOS is supported; `run_python` raises `SandboxUnavailable` elsewhere
instead of running code without isolation.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Mirrors eval.datasets / eval.splits. Not imported: the sandbox must not depend on `eval`.
RAW_DIR_ENV = "EA_LMM_RAW_DIR"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
POLL_INTERVAL_S = 0.01
MAX_OUTPUT_BYTES = 1 << 20  # per stream; the child is killed beyond this

_TRACEBACK_MARKER = "Traceback (most recent call last):"


class SandboxUnavailable(RuntimeError):
    """Raised when the platform cannot provide the required isolation."""


@dataclass(frozen=True)
class SandboxResult:
    stdout: str
    stderr: str
    exception: str | None  # last line of the traceback, e.g. "ZeroDivisionError: ..."
    traceback: str | None  # the last traceback block found in stderr
    timed_out: bool
    memory_exceeded: bool
    output_truncated: bool
    returncode: int | None
    duration_s: float

    @property
    def ok(self) -> bool:
        return (
            self.returncode == 0
            and not self.timed_out
            and not self.memory_exceeded
            and self.exception is None
        )

    def to_context(self, max_chars: int = 2000) -> str:
        """Short text for the model's context. See `format_result`."""
        return format_result(self, max_chars=max_chars)


def run_python(code: str, *, timeout_s: float = 10, memory_mb: int = 512) -> SandboxResult:
    """Run `code` in the sandbox and return what it printed and how it ended."""
    if sys.platform != "darwin" or not Path(SANDBOX_EXEC).exists():
        raise SandboxUnavailable("run_python needs macOS sandbox-exec for isolation")

    memory_limit = memory_mb << 20
    workdir = Path(tempfile.mkdtemp(prefix="sandbox-")).resolve()
    capture_dir = Path(tempfile.mkdtemp(prefix="sandbox-out-")).resolve()
    try:
        script = workdir / "main.py"
        script.write_text(code, encoding="utf-8")
        profile = _profile(workdir)
        cmd = [SANDBOX_EXEC, "-p", profile, sys.executable, "-I", "-X", "utf8", script.name]
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(workdir),
            "TMPDIR": str(workdir),
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MPLBACKEND": "Agg",
        }
        out_path, err_path = capture_dir / "stdout", capture_dir / "stderr"
        with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f:
            start = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            timed_out = memory_exceeded = output_truncated = False
            while proc.poll() is None:
                if time.monotonic() - start > timeout_s:
                    timed_out = True
                elif _footprint_bytes(proc.pid) > memory_limit:
                    memory_exceeded = True
                elif max(out_f.tell(), err_f.tell(), _size(out_path), _size(err_path)) > MAX_OUTPUT_BYTES:
                    output_truncated = True
                if timed_out or memory_exceeded or output_truncated:
                    _kill(proc)
                    break
                time.sleep(POLL_INTERVAL_S)
            returncode = proc.wait()
            duration = time.monotonic() - start

        stdout = _read_capped(out_path)
        # Show the script as "main.py" instead of its random temp path.
        stderr = _read_capped(err_path).replace(f"{workdir}/", "")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(capture_dir, ignore_errors=True)

    tb, exc = _parse_traceback(stderr)
    if memory_exceeded and exc is None:
        exc = f"MemoryError: memory limit of {memory_mb} MB exceeded"
    if timed_out and exc is None:
        exc = f"TimeoutError: execution exceeded {timeout_s:g} s"
    return SandboxResult(
        stdout=stdout,
        stderr=stderr,
        exception=exc,
        traceback=tb,
        timed_out=timed_out,
        memory_exceeded=memory_exceeded,
        output_truncated=output_truncated,
        returncode=returncode,
        duration_s=round(duration, 4),
    )


def format_result(result: SandboxResult, max_chars: int = 2000) -> str:
    """Render a result as a short block of text the model can read.

    Each section is truncated in the middle so the beginning and the end
    (where the answer or the error usually is) stay visible.
    """
    budget = max(200, max_chars)
    parts: list[str] = []
    if result.timed_out:
        parts.append(f"[timed out after {result.duration_s:.1f} s]")
    if result.memory_exceeded:
        parts.append("[killed: memory limit exceeded]")
    if result.output_truncated:
        parts.append("[killed: too much output]")

    stdout = result.stdout.strip()
    if result.traceback:
        error_text = _short_traceback(result.traceback)
    elif result.exception:
        error_text = result.exception
    elif result.returncode not in (0, None) and result.stderr.strip():
        error_text = result.stderr.strip()
    else:
        error_text = ""

    if stdout:
        limit = budget if not error_text else budget * 3 // 5
        parts.append("stdout:\n" + _truncate_middle(stdout, limit))
    if error_text:
        limit = budget if not stdout else budget * 2 // 5
        parts.append("error:\n" + _truncate_middle(error_text, limit))
    if not stdout and not error_text and not parts:
        parts.append("(no output)")
    return "\n".join(parts)


def data_dirs() -> set[Path]:
    """Directories with gold answers that sandboxed code must never read."""
    dirs = {DEFAULT_RAW_DIR, SPLITS_DIR}
    env = os.environ.get(RAW_DIR_ENV)
    if env:
        dirs.add(Path(env).expanduser())
    return {d.resolve() for d in dirs}


def _profile(workdir: Path) -> str:
    """Build the sandbox-exec (SBPL) profile. Later rules override earlier ones."""
    denied_reads = {Path.home().resolve(), PROJECT_ROOT}
    allowed_reads = {workdir}
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        path = sysconfig.get_paths().get(key)
        if path:
            allowed_reads.add(Path(path).resolve())
    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        allowed_reads.add(Path(prefix).resolve())
    allowed_reads.add(Path(sys.executable).resolve().parent)
    # uv venvs reach the interpreter through symlinks under the home directory
    # (e.g. cpython-3.12-... -> cpython-3.12.13-...); each hop must be readable.
    symlinks = _symlink_hops(Path(sys.executable))

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny process-fork)",
        "(deny file-write*)",
        f"(allow file-write* (subpath {_q(workdir)}) (literal \"/dev/null\"))",
    ]
    lines += [f"(deny file-read* (subpath {_q(p)}))" for p in sorted(denied_reads)]
    # The interpreter, its stdlib and site-packages (which may live in a venv
    # inside the project) must stay readable. Project sources do not.
    lines += [f"(allow file-read* (subpath {_q(p)}))" for p in sorted(allowed_reads)]
    lines += [f"(allow file-read* (literal {_q(p)}))" for p in sorted(symlinks)]
    # Never readable, wherever they are (after the allows, so they win): gold answers
    # (raw data and splits, also outside the project) and dotenv files with secrets.
    lines += [f"(deny file-read* (subpath {_q(p)}))" for p in sorted(data_dirs())]
    lines.append('(deny file-read* (regex #"/\\.env[^/]*$"))')
    lines.append(f"(allow file-read* (subpath {_q(workdir)}))")
    return "\n".join(lines) + "\n"


def _symlink_hops(path: Path, _depth: int = 0) -> set[Path]:
    """Every symlink met while resolving `path` (components and targets)."""
    hops: set[Path] = set()
    if _depth > 40:
        return hops
    current = Path(path.anchor)
    parts = path.absolute().parts[1:]
    for i, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            hops.add(current)
            target = Path(os.readlink(current))
            if not target.is_absolute():
                target = current.parent / target
            rest = Path(*parts[i + 1 :]) if i + 1 < len(parts) else Path()
            hops |= _symlink_hops(target / rest, _depth + 1)
            break
    return hops


def _q(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


_libproc = None


def _footprint_bytes(pid: int) -> int:
    """Physical memory footprint of `pid` (macOS `proc_pid_rusage`), 0 if unknown."""
    global _libproc
    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    buf = (ctypes.c_uint64 * 64)()  # rusage_info_v2 fits easily
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return 0
    # rusage_info_v2: uuid (2 x u64), user_time, system_time, pkg_idle_wkups,
    # interrupt_wkups, pageins, wired_size, resident_size, phys_footprint, ...
    return int(buf[9])


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _read_capped(path: Path) -> str:
    with open(path, "rb") as f:
        data = f.read(MAX_OUTPUT_BYTES)
    return data.decode("utf-8", errors="replace")


def _parse_traceback(stderr: str) -> tuple[str | None, str | None]:
    idx = stderr.rfind(_TRACEBACK_MARKER)
    if idx == -1:
        # SyntaxError raised while compiling the script has no "Traceback" header
        # when it comes from the top-level file; detect it by the last line.
        last = stderr.strip().splitlines()[-1] if stderr.strip() else ""
        if last.startswith(("SyntaxError", "IndentationError", "TabError")):
            return stderr.strip(), last
        return None, None
    tb = stderr[idx:].strip()
    lines = [ln for ln in tb.splitlines() if ln.strip()]
    exc = lines[-1].strip() if len(lines) > 1 else None
    return tb, exc


def _short_traceback(tb: str, max_frames: int = 3) -> str:
    """Keep the header, the last few frames from main.py and the exception line."""
    lines = tb.splitlines()
    header, body = lines[0], lines[1:]
    frames: list[list[str]] = []
    tail: list[str] = []
    for line in body:
        if line.startswith("  File "):
            frames.append([line])
        elif line.startswith("    ") and frames and not tail:
            frames[-1].append(line)
        else:
            tail.append(line)
    kept = frames[-max_frames:]
    out = [header]
    if len(frames) > len(kept):
        out.append(f"  ... {len(frames) - len(kept)} more frames")
    for frame in kept:
        out.extend(frame)
    out.extend(tail)
    return "\n".join(out)


def _truncate_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n... [{len(text) - limit} chars truncated] ...\n"
    keep = max(0, limit - len(marker))
    head = keep * 2 // 3
    return text[:head] + marker + text[len(text) - (keep - head):]
