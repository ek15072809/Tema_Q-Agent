#!/usr/bin/env python3
"""Tema_Q-Agent -- thin entry point."""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from temaq_agent.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
