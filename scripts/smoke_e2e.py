"""End-to-end smoke test: start mock server, run `agent.py --prompt ...`.

Verifies that the CLI entry point works end-to-end: the minimalist TUI
(FixAgentRuntime) is now the default, and `--classic` selects the
original TemaQCUI/AgentRuntime instead.
"""
import subprocess
import sys
import time
from pathlib import Path

import tempfile
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT  # alias
_WS = str(Path(tempfile.mkdtemp(prefix="temaq-fix-test-")))

proc = subprocess.Popen(
    [sys.executable, str(PROJECT_ROOT / "tests" / "mock_llama_server.py")],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
)
time.sleep(1.0)
if proc.poll() is not None:
    print("[FAIL] mock server did not start")
    sys.exit(1)

try:
    print("=== Test 1: agent.py --prompt (default = minimalist TUI) ===")
    out = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "agent.py"),
         "--auto",
         "--url", "http://127.0.0.1:8765",
         "--model", "mock-model",
         "--workspace", _WS,
         "--prompt", "List python files."],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(PROJECT_ROOT),
        timeout=30,
    )
    print("STDOUT (first 2000 chars):")
    print(out.stdout[:2000])
    print("STDERR (first 500 chars):")
    print(out.stderr[:500])
    print("Exit code:", out.returncode)
    assert out.returncode == 0, f"exit code {out.returncode}"
    # The FixAgentRuntime is used by default; the spinner output may
    # appear in stdout.  We can't easily assert visual elements here
    # because subprocess output strips terminal styling, but we can
    # check the exit code.

    print("\n=== Test 2: agent.py --classic --prompt ===")
    out2 = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "agent.py"),
         "--classic", "--auto",
         "--url", "http://127.0.0.1:8765",
         "--model", "mock-model",
         "--workspace", _WS,
         "--prompt", "List python files."],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(PROJECT_ROOT),
        timeout=30,
    )
    print("Exit code:", out2.returncode)
    assert out2.returncode == 0, f"exit code {out2.returncode}"

    print("\n=== Test 3: temaq_agent.py --prompt (default = minimalist TUI) ===")
    out3 = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "temaq_agent.py"),
         "--auto",
         "--url", "http://127.0.0.1:8765",
         "--model", "mock-model",
         "--workspace", _WS,
         "--prompt", "List python files."],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(PROJECT_ROOT),
        timeout=30,
    )
    print("Exit code:", out3.returncode)
    assert out3.returncode == 0, f"exit code {out3.returncode}"

    print("\nAll smoke tests passed.")
finally:
    proc.terminate()
    proc.wait(timeout=5)
