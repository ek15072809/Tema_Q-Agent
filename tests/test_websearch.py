"""Test the websearch tool's HTML parser against recorded DDG output."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from temaq_agent.tools import websearch as ws

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name}  {detail}")


SAMPLE = """
<html><body>
<div class="result results_links results_links_deep web-result">
  <div class="links_main links_deep result__body">
    <h2 class="result__title">
      <a rel="nofollow" class="result__a"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Fwhatsnew%2F3.12.html&rut=abc123">
        What's New In Python 3.12 &mdash; Python 3.12 documentation
      </a>
    </h2>
    <a class="result__snippet" href="//duckduckgo.com/l/?uddg=...">
      This article explains the new features in Python 3.12, compared to 3.11.
    </a>
  </div>
</div>

<div class="result">
  <h2><a class="result__a"
         href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.python.org%2Fdownloads%2Frelease%2Fpython-3120%2F">
    Python 3.12.0 Release
  </a></h2>
  <a class="result__snippet">Python 3.12.0 is the newest major release.</a>
</div>

<div class="result">
  <h2><a class="result__a"
         href="https://real-link.example.com/page">Direct link</a></h2>
  <a class="result__snippet">No redirect.</a>
</div>
</body></html>
"""

print("=== WebSearch parser ===")
results = ws._parse_ddg_html(SAMPLE)
check("parses 3 results", len(results) == 3, f"got {len(results)}")
check("result 0 URL decoded",
      results[0]["url"] == "https://docs.python.org/3/whatsnew/3.12.html",
      results[0]["url"])
check("result 0 title", "Python 3.12" in results[0]["title"])
check("result 0 snippet", "new features" in results[0]["snippet"])
check("result 1 URL decoded",
      results[1]["url"] == "https://www.python.org/downloads/release/python-3120/")
check("result 2 direct URL preserved",
      results[2]["url"] == "https://real-link.example.com/page")

print("\n=== href decoder ===")
check("empty href", ws._decode_ddg_href("") == "")
check("direct https", ws._decode_ddg_href("https://example.com") == "https://example.com")
check("protocol-relative",
      ws._decode_ddg_href("//example.com/x") == "https://example.com/x")
check("uddg decoded",
      ws._decode_ddg_href("//duckduckgo.com/l/?uddg=https%3A%2F%2Ffoo.example.com%2Fbar")
      == "https://foo.example.com/bar")

print(f"\n=== Summary: {PASS} passed, {FAIL} failed ===")
if __name__ == "__main__":
    sys.exit(0 if FAIL == 0 else 1)
