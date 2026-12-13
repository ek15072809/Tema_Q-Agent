"""Manual visual test of the default (minimalist TUI) CUI, v3.1.0.

Prints a sample welcome header and a few sample tool calls/results so
we can eyeball the visual layout without needing a real LLM server.
"""
import sys
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console

from temaq_agent import config as temaq_config
import tempfile

# Use a temp HOME so we don't touch the real one.
tmp = tempfile.mkdtemp()
temaq_config.TEMAQ_HOME = Path(tmp) / ".temaq"
temaq_config.SESSIONS_DIR = temaq_config.TEMAQ_HOME / "sessions"
temaq_config.HISTORY_FILE = temaq_config.TEMAQ_HOME / "history"
temaq_config.TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
temaq_config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

from temaq_agent.agents import builtin_agents
from temaq_agent.cui_fix import (
    FixAgentRuntime, FixCUI, TOOL_CALL_MARKER, TOOL_RESULT_BRANCH,
    SPINNER_FRAMES, SPINNER_WORDS,
)
from temaq_agent.llm import LlamaCppClient
from temaq_agent.session import Session
from temaq_agent.tools import default_tools


def main():
    workspace = Path(tmp) / "workspace"
    workspace.mkdir()
    (workspace / "main.py").write_text("print('hello')\n")
    (workspace / "util.py").write_text("def add(a,b): return a+b\n")

    agents = builtin_agents()
    ag = agents["build"]
    sess = Session.new("build", workspace)
    sess.save()
    client = LlamaCppClient("http://127.0.0.1:8080", "demo-model")
    rt = FixAgentRuntime(
        agent=ag, client=client, session=sess,
        registry=default_tools(), workspace=workspace,
        rules_text="", auto_mode=True,
    )

    console = Console()  # default console -> real terminal
    cui = FixCUI(rt, agents, "", True, console)

    # Print the welcome header (no box, plain text -- matches official CLI)
    cui.render_header()
    console.print()

    # Simulate a user prompt echo + assistant response + tool calls
    console.print("[bold cyan]>[/] List python files and run them.")
    console.print()

    # Simulate tool calls with the official markers
    rt._render_tool_call(console, "Glob", {"pattern": "**/*.py"})
    rt._render_tool_result(console, "Glob", {"count": 2})

    rt._render_tool_call(console, "Read", {"filePath": "main.py"})
    rt._render_tool_result(console, "Read",
                           {"content": "print('hello')", "lines": 1})

    rt._render_tool_call(console, "Bash", {"command": "python main.py"})
    rt._render_tool_result(console, "Bash",
                           {"stdout": "hello\n", "exitCode": 0})

    rt._render_tool_call(console, "Write",
                         {"filePath": "out.txt", "content": "done"})
    rt._render_tool_result(console, "Write",
                           {"filePath": "out.txt", "lines": 1})

    # Simulate an error case
    rt._render_tool_call(console, "Bash", {"command": "rm -rf /"})
    rt._render_tool_result(console, "Bash",
                           {"error": "blocked by sandbox: rm -rf on root filesystem"})

    # Simulate an assistant markdown response
    console.print()
    from rich.markdown import Markdown
    console.print(Markdown(
        "I found 2 Python files in the workspace. `main.py` prints "
        "`hello` and `util.py` defines an `add` function.\n\n"
        "**Summary:**\n"
        "- Ran `main.py` -> output: `hello`\n"
        "- Wrote `out.txt` (1 line)\n"
        "- The sandbox blocked `rm -rf /` as expected"
    ))
    console.print()

    # Show the prompt again
    console.print("[bold cyan]>[/] _")

    # Show the spinner frames and words for reference
    console.print()
    console.print("[dim]-- spinner frames (5, no U+2733 emoji) --[/]")
    console.print("  " + "  ".join(SPINNER_FRAMES))
    console.print("[dim]-- spinner words (subset) --[/]")
    console.print("  " + "  ".join(SPINNER_WORDS[:12]))

    console.print()
    console.print("[dim]-- visual marker reference --[/]")
    console.print(f"  tool call marker  : {TOOL_CALL_MARKER!r}  (U+27D0 WHITE DIAMOND WITH CENTRED DOT)")
    console.print(f"  tool result branch: {TOOL_RESULT_BRANCH!r}  (U+23BF DENTISTRY SYMBOL LIGHT VERTICAL AND BOTTOM RIGHT)")
    console.print(f"  user prompt       : '>'  (ASCII greater-than sign)")


if __name__ == "__main__":
    main()
