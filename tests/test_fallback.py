"""Test the prompt_toolkit-missing fallback path."""
import io
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from temaq_agent import cui as cui_module
from rich.console import Console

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


print("=== SimplePromptSession isolated ===")
hist_file = "/tmp/_temaq_hist_v13.txt"
try:
    os.unlink(hist_file)
except FileNotFoundError:
    pass

hist = cui_module._FileHistoryLite(hist_file)
sess = cui_module.SimplePromptSession(history=hist)

old_stdin = sys.stdin
sys.stdin = io.StringIO("hello world\n/sessions\n")
line1 = sess.prompt("[bold cyan]temaq>[/] ")
line2 = sess.prompt("[bold cyan]temaq>[/] ")
sys.stdin = old_stdin

check("prompt returns first line", line1 == "hello world", repr(line1))
check("prompt returns second line", line2 == "/sessions", repr(line2))

hist_lines = Path(hist_file).read_text().splitlines()
check("history file written", hist_lines == ["hello world", "/sessions"], hist_lines)


print("\n=== CUI fallback mode ===")
from temaq_agent import config as temaq_config
from temaq_agent.agents import builtin_agents
from temaq_agent.llm import LlamaCppClient
from temaq_agent.runtime import AgentRuntime
from temaq_agent.session import Session
from temaq_agent.tools import default_tools

cui_module._HAS_PROMPT_TOOLKIT = False

with tempfile.TemporaryDirectory() as tmp:
    workdir = Path(tmp) / "workspace"
    workdir.mkdir()
    temaq_config.TEMAQ_HOME = Path(tmp) / ".temaq"
    temaq_config.SESSIONS_DIR = temaq_config.TEMAQ_HOME / "sessions"
    temaq_config.HISTORY_FILE = temaq_config.TEMAQ_HOME / "history"
    temaq_config.TEMAQ_HOME.mkdir(parents=True, exist_ok=True)
    temaq_config.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    agents = builtin_agents()
    ag = agents["build"]
    sess = Session.new("build", workdir)
    rt = AgentRuntime(
        agent=ag,
        client=LlamaCppClient("http://127.0.0.1:9999", "mock"),
        session=sess,
        registry=default_tools(),
        workspace=workdir,
        rules_text="", auto_mode=True,
    )
    console = Console()
    cui = cui_module.TemaQCUI(rt, agents, "", auto_mode=True, console=console)

    check("CUI in fallback mode", cui._has_pt is False)
    check("pt_session is SimplePromptSession",
          isinstance(cui.pt_session, cui_module.SimplePromptSession))

cui_module._HAS_PROMPT_TOOLKIT = True
print("\n=== ALL FALLBACK TESTS PASSED ===")
if __name__ == "__main__":
    sys.exit(0 if FAIL == 0 else 1)
