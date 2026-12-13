#!/usr/bin/env python3
"""Tema_Q-Agent -- thin entry point.

This file is a stable alias for `temaq_agent.py`.  Either script can be
used to launch the agent; both accept the same flags, including
`--classic` which switches the CUI to the original TemaQCUI (the
minimalist TUI is used by default).
"""

import os
import sys
import subprocess

os.environ["TEMAQ_BROWSER_HEADLESS"] = "0"

# 1. playwright パッケージがなければインストール
try:
    import playwright
except ImportError:
    print("Install Playwright")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "playwright"])

# 2. Chromiumブラウザがなければインストール
try:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        browser.close()
except Exception as e:
    print("Download Chromium")
    subprocess.check_call([sys.executable, "-m", "playwright", "install", "chromium"])

print("Prepared Playwright")

from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from temaq_agent.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
