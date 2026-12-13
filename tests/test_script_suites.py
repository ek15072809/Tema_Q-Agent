"""Run the script-style suites as subprocesses (v19.2.0)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [
    "test_chat_template_norm.py",
    "test_fallback.py",
    "test_thinking.py",
    "test_websearch.py",
    "test_temaq.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_suite(script):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tests" / script)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(ROOT), timeout=600,
    )
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
    assert proc.returncode == 0, f"{script} exited {proc.returncode}:\n{tail}"
