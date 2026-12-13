"""End-to-end test of the default (minimalist TUI) CUI mode against the
mock llama server.

This test:
  * starts the mock LLM server (from tests/mock_llama_server.py)
  * builds a FixAgentRuntime + FixCUI against it
  * runs a single step
  * captures the rendered output and verifies it uses the
    minimalist-TUI markers (the U+27D0 tool-call marker and the
    U+23BF tool-result branch), and that NO emojis are emitted.

v3.1.0 verification:
  * The tool-call marker is U+27D0 WHITE DIAMOND WITH CENTRED DOT.
  * The tool-result branch is U+23BF DENTISTRY SYMBOL LIGHT VERTICAL
    AND BOTTOM RIGHT.
  * The user prompt is ">" (ASCII greater-than sign).
  * The spinner frames are the official 5-frame sequence (excluding
    U+2733 EIGHT SPOKED ASTERISK, which has Emoji_Presentation).
  * No third-party brand names appear in any source file.
  * No emoji codepoints are emitted by the CUI.
"""
from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console

from temaq_agent import config as temaq_config
from temaq_agent.agents import builtin_agents
from temaq_agent.cui_fix import (
    FixAgentRuntime, FixCUI, TOOL_CALL_MARKER, TOOL_RESULT_BRANCH,
    SPINNER_FRAMES, SPINNER_WORDS, summarize_tool_result,
)
from temaq_agent.llm import LlamaCppClient
from temaq_agent.session import Session
from temaq_agent.tools import default_tools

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


# Emoji detection -- this regex matches the standard Unicode emoji ranges.
# If anything in the captured output matches, the test fails.
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"   # Misc symbols and pictographs + emoticons + transport + supplemental
    "\U0001FA00-\U0001FAFF"   # Symbols and Pictographs Extended-A
    "\U0001F600-\U0001F64F"   # Emoticons
    "\U0001F680-\U0001F6FF"   # Transport and Map Symbols
    "\U00002600-\U000026FF"   # Misc Symbols (some emoji)
    "\U00002700-\U000027BF"   # Dingbats (some emoji)
    "\U0001F1E0-\U0001F1FF"   # Regional indicators (flags)
    "]+",
    flags=re.UNICODE,
)


# Whitelist of codepoints used by FixCUI that look emoji-ish but are
# technically plain text symbols (Unicode "Symbol, Other" category
# with no Emoji_Presentation=Yes property).  Box-drawing characters
# (U+2500-257F) are also included -- they are "Symbol, Other" and
# have no emoji presentation.
SAFE_CODEPOINTS = {
    0x23FA,  # BLACK CIRCLE FOR RECORD
    0x23BF,  # DENTISTRY SYMBOL LIGHT VERTICAL AND BOTTOM RIGHT
    0x2500,  # BOX DRAWINGS LIGHT HORIZONTAL
    0x2501,  # BOX DRAWINGS HEAVY HORIZONTAL
    0x2502,  # BOX DRAWINGS LIGHT VERTICAL
    0x2503,  # BOX DRAWINGS HEAVY VERTICAL
    0x250C,  # BOX DRAWINGS LIGHT DOWN AND RIGHT
    0x250F,  # BOX DRAWINGS HEAVY DOWN AND RIGHT
    0x2510,  # BOX DRAWINGS LIGHT DOWN AND LEFT
    0x2513,  # BOX DRAWINGS HEAVY DOWN AND LEFT
    0x2514,  # BOX DRAWINGS LIGHT UP AND RIGHT
    0x2517,  # BOX DRAWINGS HEAVY UP AND RIGHT
    0x2518,  # BOX DRAWINGS LIGHT UP AND LEFT
    0x251B,  # BOX DRAWINGS HEAVY UP AND LEFT
    0x251C,  # BOX DRAWINGS LIGHT VERTICAL AND RIGHT
    0x2523,  # BOX DRAWINGS HEAVY VERTICAL AND RIGHT
    0x2524,  # BOX DRAWINGS LIGHT VERTICAL AND LEFT
    0x252B,  # BOX DRAWINGS HEAVY VERTICAL AND LEFT
    0x2550,  # BOX DRAWINGS DOUBLE HORIZONTAL
    0x2551,  # BOX DRAWINGS DOUBLE VERTICAL
    0x2554,  # BOX DRAWINGS DOUBLE DOWN AND RIGHT
    0x2557,  # BOX DRAWINGS DOUBLE DOWN AND LEFT
    0x255A,  # BOX DRAWINGS DOUBLE UP AND RIGHT
    0x255D,  # BOX DRAWINGS DOUBLE UP AND LEFT
    0x256D,  # ARC DOWN-RIGHT (rounded corner)
    0x256E,  # ARC DOWN-LEFT (rounded corner)
    0x256F,  # ARC UP-LEFT (rounded corner)
    0x2570,  # ARC UP-RIGHT (rounded corner)
    0x25B8,  # BLACK RIGHT-POINTING SMALL TRIANGLE
    0x00B7,  # MIDDLE DOT
    0x2722,  # FOUR TEARDROP-SPOKED ASTERISK
    0x2736,  # SIX POINTED BLACK STAR
    0x273B,  # TEARDROP-SPOKED ASTERISK
    0x273D,  # HEAVY TEARDROP-SPOKED ASTERISK
    0x2713,  # CHECK MARK (used in original CUI, not emoji)
    0x2192,  # RIGHTWARDS ARROW (used in original CUI, not emoji)
    0x25CB,  # WHITE CIRCLE (used in original CUI, not emoji)
}


def is_emoji(ch: str) -> bool:
    """Return True if `ch` would be rendered as an emoji by default."""
    if not ch:
        return False
    for c in ch:
        cp = ord(c)
        if cp in SAFE_CODEPOINTS:
            continue
        if EMOJI_RE.match(c):
            return True
    return False


def main() -> int:
    # Start the mock llama server.
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "tests" / "mock_llama_server.py")],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    time.sleep(1.0)
    if proc.poll() is not None:
        print("[FAIL] mock server did not start")
        return 1

    try:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp) / "workspace"
            workdir.mkdir()
            (workdir / "main.py").write_text("print('hello')\n")

            temaq_config.TEMAQ_HOME = Path(tmp) / ".temaq"
            temaq_config.SESSIONS_DIR = temaq_config.TEMAQ_HOME / "sessions"
            temaq_config.HISTORY_FILE = temaq_config.TEMAQ_HOME / "history"
            temaq_config.TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
            temaq_config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

            client = LlamaCppClient("http://127.0.0.1:8765", "mock-model")
            check("mock server ping", client.ping())

            agents = builtin_agents()
            ag = agents["build"]
            sess = Session.new("build", workdir)
            sess.save()
            rt = FixAgentRuntime(
                agent=ag, client=client, session=sess,
                registry=default_tools(), workspace=workdir,
                rules_text="", auto_mode=True, max_steps=10,
            )

            # Capture rendered output.
            buf = io.StringIO()
            console = Console(
                file=buf, force_terminal=False, color_system=None,
                width=120, record=True,
            )

            print("\n=== 1. Tool-call marker rendering (U+27D0) ===")
            rt._render_tool_call(console, "Read", {"filePath": "main.py"})
            out = buf.getvalue()
            check("tool call line contains U+23FA marker",
                  TOOL_CALL_MARKER in out, repr(out))
            check("tool call line contains tool name",
                  "Read" in out, repr(out))
            check("tool call line contains filePath arg",
                  "main.py" in out, repr(out))
            # Format: "<marker> <Name>(<args>)"
            check("tool call uses parenthesis format",
                  "Read(filePath=" in out, repr(out))

            print("\n=== 2. Tool-result rendering (U+23BF) ===")
            buf.seek(0); buf.truncate(0)
            rt._render_tool_result(console, "Read",
                                   {"content": "print('hello')", "lines": 1})
            out = buf.getvalue()
            check("tool result line contains U+23BF branch",
                  TOOL_RESULT_BRANCH in out, repr(out))
            # The summary should say "Read 1 lines", not a JSON blob.
            check("tool result uses 'Read N lines' summary",
                  "Read 1 lines" in out, repr(out))

            # Verify various summarizers
            print("\n=== 3. Per-tool summarizers ===")
            check("Read summary",
                  summarize_tool_result("read", {"lines": 38}) == "Read 38 lines",
                  summarize_tool_result("read", {"lines": 38}))
            check("Write summary",
                  "Wrote" in summarize_tool_result("write",
                                                   {"filePath": "x.py", "lines": 5}),
                  summarize_tool_result("write", {"filePath": "x.py", "lines": 5}))
            check("Bash summary with stdout",
                  summarize_tool_result("bash",
                                        {"stdout": "hello\n", "exitCode": 0}) == "hello",
                  summarize_tool_result("bash", {"stdout": "hello\n", "exitCode": 0}))
            check("Bash summary without stdout",
                  summarize_tool_result("bash", {"exitCode": 0}) == "Exit code 0",
                  summarize_tool_result("bash", {"exitCode": 0}))
            check("Glob summary",
                  summarize_tool_result("glob", {"count": 3}) == "Found 3 files",
                  summarize_tool_result("glob", {"count": 3}))
            check("Grep summary",
                  summarize_tool_result("grep", {"count": 5}) == "Found 5 matches",
                  summarize_tool_result("grep", {"count": 5}))
            check("WebSearch summary",
                  summarize_tool_result("websearch",
                                        {"results": [{}, {}]}) == "Found 2 results",
                  summarize_tool_result("websearch", {"results": [{}, {}]}))
            check("Error summary",
                  summarize_tool_result("read",
                                        {"error": "no such file"}) == "Error: no such file",
                  summarize_tool_result("read", {"error": "no such file"}))

            print("\n=== 4. Welcome header (bordered panel) ===")
            buf.seek(0); buf.truncate(0)
            cui = FixCUI(rt, agents, "", True, console)
            cui.render_header()
            out = buf.getvalue()
            check("welcome header contains app name",
                  "Tema_Q-Agent" in out, repr(out))
            from temaq_agent import __version__ as _pkg_ver
            check("welcome header contains version",
                  _pkg_ver in out, repr(out))
            check("welcome header contains 'Tips for getting started'",
                  "Tips for getting started" in out, repr(out))
            check("welcome header contains 'cwd:'",
                  "cwd:" in out, repr(out))
            # The new design uses a bordered panel (matching the visual
            # style of modern terminal coding agents).  Rich's default
            # Panel uses rounded box-drawing corners (U+256D/256E/256F/2570)
            # or square corners (U+250C/2510/2514/2518).  Either is fine.
            has_box = (
                # rounded corners
                "\u256D" in out or "\u256E" in out or
                "\u256F" in out or "\u2570" in out or
                # square corners
                "\u250C" in out or "\u2510" in out or
                "\u2514" in out or "\u2518" in out or
                # box horizontal/vertical
                "\u2500" in out or "\u2502" in out
            )
            check("welcome header uses a bordered panel",
                  has_box, "no box-drawing chars found in: " + repr(out[:400]))
            check("welcome header contains welcome greeting",
                  "Ready to work" in out, repr(out[:400]))
            check("welcome header contains model info",
                  "model:" in out, repr(out[:400]))

            print("\n=== 5. User prompt (ASCII '>') ===")
            check("PROMPT_PREFIX is '>' (ASCII greater-than sign)",
                  cui.PROMPT_PREFIX.strip("[]").strip() == ">" or
                  cui.PROMPT_PREFIX.replace("[bold cyan]", "").replace("[/]", "").strip() == ">",
                  repr(cui.PROMPT_PREFIX))

            print("\n=== 6. End-to-end step with FixAgentRuntime ===")
            buf.seek(0); buf.truncate(0)
            final = rt.step("List python files.", console)
            out = buf.getvalue()
            check("step returned a final string",
                  isinstance(final, str) and len(final) > 0, repr(final)[:200])
            check("step output contains U+23FA tool-call markers",
                  TOOL_CALL_MARKER in out, "missing marker in:\n" + out[:1000])
            check("step output contains U+23BF tool-result branches",
                  TOOL_RESULT_BRANCH in out, "missing branch in:\n" + out[:1000])

            print("\n=== 7. No emojis anywhere in the output ===")
            check("no emoji codepoints in step output",
                  not is_emoji(out),
                  "found emoji-class char in: " + repr(out[:400]))

            print("\n=== 8. Spinner frames are all non-emoji ===")
            all_safe = all(not is_emoji(f) for f in SPINNER_FRAMES)
            check("all SPINNER_FRAMES are non-emoji", all_safe,
                  repr(SPINNER_FRAMES))
            all_safe = all(not is_emoji(w) for w in SPINNER_WORDS)
            check("all SPINNER_WORDS are non-emoji", all_safe,
                  repr(SPINNER_WORDS))

            # Verify the spinner is exactly 5 frames and does NOT include
            # U+2733 (EIGHT SPOKED ASTERISK, which has Emoji_Presentation).
            check("spinner has exactly 5 frames",
                  len(SPINNER_FRAMES) == 5, repr(SPINNER_FRAMES))
            check("spinner does NOT include U+2733",
                  "\u2733" not in SPINNER_FRAMES, repr(SPINNER_FRAMES))
            # Verify the spinner includes the 5 official non-emoji frames.
            for frame in ["\u00B7", "\u273B", "\u273D", "\u2736", "\u2722"]:
                check(f"spinner includes {hex(ord(frame))}",
                      frame in SPINNER_FRAMES, repr(SPINNER_FRAMES))

            print("\n=== 9. No third-party brand names in source ===")
            src_dir = PROJECT_ROOT / "temaq_agent"
            brand_found = []
            for src in src_dir.rglob("*.py"):
                try:
                    text = src.read_text(encoding="utf-8")
                except Exception:
                    continue
                # case-insensitive whole-word search for the third-party
                # brand name that must not appear in this codebase.
                if re.search(r"\bclaude\b", text, flags=re.IGNORECASE):
                    brand_found.append(str(src))
            check("no third-party brand name in temaq_agent/*.py",
                  not brand_found,
                  "found in: " + ", ".join(brand_found))

            agent_py = PROJECT_ROOT / "agent.py"
            if agent_py.exists():
                text = agent_py.read_text(encoding="utf-8")
                check("no third-party brand name in agent.py",
                      not re.search(r"\bclaude\b", text, flags=re.IGNORECASE))

            # Spinner verbs must not include the brand-derived verb.
            check("SPINNER_WORDS does not contain brand-derived verb",
                  "Clauding" not in SPINNER_WORDS, repr(SPINNER_WORDS))

            print("\n=== 10. --classic flag is in argparse ===")
            smoke = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "temaq_agent.py"), "--help"],
                capture_output=True, text=True, cwd=str(PROJECT_ROOT),
            )
            check("--help lists --classic", "--classic" in smoke.stdout, smoke.stdout)
            smoke2 = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "agent.py"), "--help"],
                capture_output=True, text=True, cwd=str(PROJECT_ROOT),
            )
            check("agent.py --help lists --classic", "--classic" in smoke2.stdout,
                  smoke2.stdout + smoke2.stderr)

            print("\n=== 11. Version matches package ===")
            from temaq_agent import __version__ as ver
            check("__version__ matches --version output source", bool(ver), repr(ver))
            v_proc = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "temaq_agent.py"), "--version"],
                capture_output=True, text=True, cwd=str(PROJECT_ROOT),
            )
            check("--version prints package version",
                  ver in v_proc.stdout, v_proc.stdout)

    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print(f"\n=== Summary: {PASS} passed, {FAIL} failed ===")
    return 0 if FAIL == 0 else 1


def test_fix_cui_main():
    """pytest entry point (v19.2.0) -- runs the scripted suite."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
