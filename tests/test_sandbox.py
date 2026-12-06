import sys
from pathlib import Path

import pytest

from harness.sandbox import PROJECT_ROOT, SandboxResult, format_result, run_python

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox needs macOS sandbox-exec")


def test_normal_output_and_numpy():
    r = run_python("import math, numpy as np\nprint(math.sqrt(16), int(np.arange(5).sum()))")
    assert r.ok
    assert r.stdout.strip() == "4.0 10"
    assert r.returncode == 0
    assert not r.timed_out and r.exception is None
    assert r.duration_s > 0


def test_exception_is_reported():
    r = run_python("def f():\n    return 1 / 0\nprint('before')\nf()")
    assert not r.ok
    assert r.stdout.strip() == "before"
    assert r.exception == "ZeroDivisionError: division by zero"
    assert "Traceback" in r.traceback
    ctx = r.to_context()
    assert "ZeroDivisionError" in ctx and "before" in ctx


def test_syntax_error_is_reported():
    r = run_python("print(1 +")
    assert r.exception is not None and r.exception.startswith("SyntaxError")
    assert "SyntaxError" in r.to_context()


def test_infinite_loop_times_out():
    r = run_python("while True:\n    pass", timeout_s=1)
    assert r.timed_out
    assert r.duration_s < 5
    assert "timed out" in r.to_context()


def test_memory_blowup_is_killed():
    code = "chunks = []\nwhile True:\n    chunks.append(bytearray(b'x' * (50 << 20)))"
    r = run_python(code, memory_mb=256, timeout_s=20)
    assert r.memory_exceeded or (r.exception or "").startswith("MemoryError")
    assert not r.timed_out
    assert "memory" in r.to_context().lower()


def test_network_is_blocked():
    code = (
        "import socket\n"
        "s = socket.create_connection(('1.1.1.1', 80), timeout=3)\n"
        "print('connected')"
    )
    r = run_python(code)
    assert "connected" not in r.stdout
    assert r.exception is not None and "PermissionError" in r.exception


def test_dns_is_blocked():
    r = run_python("import socket\nprint(socket.gethostbyname('example.com'))")
    assert r.exception is not None
    assert r.stdout.strip() == ""


@pytest.mark.parametrize("rel", ["pyproject.toml", "src/harness/sandbox.py", "tests/test_sandbox.py"])
def test_reading_project_files_is_blocked(rel):
    path = PROJECT_ROOT / rel
    assert path.exists()
    r = run_python(f"print(open({str(path)!r}).read()[:50])")
    assert r.stdout == ""
    assert r.exception is not None and "PermissionError" in r.exception


def test_listing_project_dir_is_blocked():
    r = run_python(f"import os\nprint(os.listdir({str(PROJECT_ROOT)!r}))")
    assert r.stdout == ""
    assert "PermissionError" in (r.exception or "")


def test_reading_home_is_blocked():
    r = run_python(f"import os\nprint(os.listdir({str(Path.home())!r}))")
    assert "PermissionError" in (r.exception or "")
    assert r.stdout == ""


def test_writes_outside_cwd_are_blocked_but_cwd_is_writable():
    code = (
        "open('ok.txt', 'w').write('hi')\n"
        "print(open('ok.txt').read())\n"
        f"open({str(PROJECT_ROOT / 'pwned.txt')!r}, 'w').write('x')"
    )
    r = run_python(code)
    assert r.stdout.strip() == "hi"
    assert "PermissionError" in (r.exception or "")
    assert not (PROJECT_ROOT / "pwned.txt").exists()


def test_subprocess_is_blocked():
    r = run_python("import subprocess\nprint(subprocess.run(['echo', 'hi'], capture_output=True).stdout)")
    assert "hi" not in r.stdout
    assert r.exception is not None


def test_parent_environment_is_not_leaked(monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN_FOR_TEST", "s3cr3t")
    r = run_python("import os\nprint(os.environ.get('SECRET_TOKEN_FOR_TEST'))")
    assert r.stdout.strip() == "None"


def test_huge_output_is_capped():
    r = run_python("while True:\n    print('x' * 1000)", timeout_s=10)
    assert r.output_truncated
    assert len(r.to_context(max_chars=500)) < 700


def test_to_context_truncates_long_output():
    r = SandboxResult(
        stdout="a" * 5000 + "END",
        stderr="",
        exception=None,
        traceback=None,
        timed_out=False,
        memory_exceeded=False,
        output_truncated=False,
        returncode=0,
        duration_s=0.1,
    )
    text = format_result(r, max_chars=300)
    assert len(text) < 400
    assert "truncated" in text
    assert text.rstrip().endswith("END")


def test_to_context_no_output():
    assert run_python("x = 1").to_context() == "(no output)"


def test_data_dirs_are_denied_even_outside_the_project(tmp_path, monkeypatch):
    """Gold answers (raw data, splits) stay unreadable, also via EA_LMM_RAW_DIR."""
    from harness.sandbox import DEFAULT_RAW_DIR, SPLITS_DIR, _profile

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "gold.jsonl").write_text("secret answer\n")
    other = tmp_path / "other.txt"
    other.write_text("readable\n")
    monkeypatch.setenv("EA_LMM_RAW_DIR", str(raw))
    profile = _profile(tmp_path / "work")
    for d in (raw.resolve(), DEFAULT_RAW_DIR.resolve(), SPLITS_DIR.resolve()):
        assert f'(deny file-read* (subpath "{d}"))' in profile
    r = run_python(f"print(open({str(raw / 'gold.jsonl')!r}).read())")
    assert r.stdout == "" and "PermissionError" in (r.exception or "")
    assert run_python(f"print(open({str(other)!r}).read())").stdout.strip() == "readable"
