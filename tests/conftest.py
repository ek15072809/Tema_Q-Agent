"""pytest collection config (v19.2.0).

The original suites are script-style (top-level checks + sys.exit).
They are run as subprocesses by ``test_script_suites.py`` instead of
being imported during collection -- importing them used to raise
``SystemExit`` mid-collection and made ``pytest tests/`` report
"no tests ran".  ``test_fix_cui.py`` has a proper ``main()`` and is
collected natively.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

collect_ignore = [
    "test_temaq.py",
    "test_thinking.py",
    "test_chat_template_norm.py",
    "test_fallback.py",
    "test_websearch.py",
]
