"""Take verification screenshots: web UI (desktop/mobile, settings,
sessions, files, a mock-LLM turn) and the CLI welcome panel.

Usage:  python scripts/take_screenshots.py
Output: docs/screenshots/*.png
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

WS = Path(tempfile.mkdtemp(prefix="temaq-shot-ws-"))
(WS / "hello.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
(WS / "note.txt").write_text("screenshot workspace\n", encoding="utf-8")

PORT = 8899
MOCK_PORT = 8765


def wait_url(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def cli_panel_screenshot() -> Path:
    os.environ.pop("TERM", None)  # let prompt_toolkit use the Win32 output
    from rich.console import Console
    from temaq_agent.agents import builtin_agents
    from temaq_agent.runtime import AgentRuntime
    from temaq_agent.session import Session
    from temaq_agent.tools import default_tools
    from types import SimpleNamespace

    console = Console(record=True, width=110, force_terminal=True,
                      color_system="truecolor", legacy_windows=False)
    console.no_color = False
    client = SimpleNamespace(model="mock-model",
                             base_url="http://127.0.0.1:8765", timeout=60)
    ag = builtin_agents()["build"]
    sess = Session.new("build", WS)
    rt = AgentRuntime(agent=ag, client=client, session=sess,
                      registry=default_tools(), workspace=WS)
    from temaq_agent.cui_fix import FixCUI
    cui = FixCUI(rt, builtin_agents(), "", False, console)
    # Swap in a clean recording console (drops the init-time note).
    console = Console(record=True, width=110, force_terminal=True,
                      color_system="truecolor", legacy_windows=False)
    console.no_color = False
    cui.console = console
    cui.render_header()
    console.print()
    console.print("[bold cyan]>[/] List python files.", style="white")
    html = console.export_html(inline_styles=True)
    html = html.replace("</body>", "<style>body{background:#000!important}</style></body>")
    html_path = OUT / "_cli_panel.html"
    html_path.write_text(html, encoding="utf-8")

    from playwright.sync_api import sync_playwright
    out = OUT / "cli-welcome.png"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1152, "height": 640})
        page.goto(html_path.as_uri())
        page.wait_for_timeout(400)
        page.screenshot(path=str(out))
        browser.close()
    html_path.unlink(missing_ok=True)
    print(f"[shot] {out}")
    return out


def web_screenshots() -> None:
    mock = subprocess.Popen(
        [sys.executable, str(ROOT / "tests" / "mock_llama_server.py")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "temaq_agent.py"), "--server", "--auto",
         "--url", f"http://127.0.0.1:{MOCK_PORT}", "--model", "mock-model",
         "--workspace", str(WS), "--port", str(PORT),
         "--host", "127.0.0.1"],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_url(f"http://127.0.0.1:{PORT}/state"), "web server did not start"
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 820})
            page.goto(f"http://127.0.0.1:{PORT}/")
            page.wait_for_selector("#output", timeout=10000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUT / "web-ui-desktop.png"))
            print("[shot] web-ui-desktop.png")

            # Slash candidates appear as soon as "/" is typed.
            page.fill("#input-field", "/")
            page.wait_for_selector("#autocomplete .ac-item", timeout=5000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "web-ui-slash.png"))
            print("[shot] web-ui-slash.png")
            page.fill("#input-field", "")

            # One mock-LLM turn (tool calls + diff preview + answer).
            page.fill("#input-field", "List python files.")
            page.press("#input-field", "Enter")
            page.wait_for_timeout(9000)
            page.screenshot(path=str(OUT / "web-ui-turn.png"))
            print("[shot] web-ui-turn.png")

            page.click("#btn-settings")
            page.wait_for_selector("#settings-form input, #settings-form select", timeout=5000)
            page.wait_for_timeout(600)
            page.screenshot(path=str(OUT / "web-ui-settings.png"))
            print("[shot] web-ui-settings.png")
            page.keyboard.press("Escape")

            page.click("#btn-files")
            page.wait_for_selector("#files-list .list-item", timeout=5000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "web-ui-files.png"))
            print("[shot] web-ui-files.png")
            page.keyboard.press("Escape")

            page.click("#btn-sessions")
            page.wait_for_selector("#sessions-list .list-item", timeout=5000)
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "web-ui-sessions.png"))
            print("[shot] web-ui-sessions.png")

            mobile = browser.new_page(viewport={"width": 390, "height": 800})
            mobile.goto(f"http://127.0.0.1:{PORT}/")
            mobile.wait_for_timeout(1500)
            mobile.screenshot(path=str(OUT / "web-ui-mobile.png"))
            print("[shot] web-ui-mobile.png")

            # Fresh server whose FIRST client is a phone: the welcome
            # panel must render at phone width without breaking.
            server.terminate()
            try:
                server.wait(timeout=5)
            except Exception:
                pass
            server2 = subprocess.Popen(
                [sys.executable, str(ROOT / "temaq_agent.py"), "--server", "--auto",
                 "--url", f"http://127.0.0.1:{MOCK_PORT}", "--model", "mock-model",
                 "--workspace", str(WS), "--port", str(PORT),
                 "--host", "127.0.0.1"],
                cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                assert wait_url(f"http://127.0.0.1:{PORT}/state"), "restarted server"
                phone = browser.new_page(viewport={"width": 390, "height": 800})
                phone.goto(f"http://127.0.0.1:{PORT}/")
                phone.wait_for_timeout(2500)
                phone.screenshot(path=str(OUT / "web-ui-mobile-boot.png"))
                print("[shot] web-ui-mobile-boot.png")
            finally:
                server2.terminate()
            browser.close()
    finally:
        server.terminate()
        mock.terminate()
        try:
            server.wait(timeout=5)
            mock.wait(timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    cli_panel_screenshot()
    web_screenshots()
    print("done:", sorted(p.name for p in OUT.glob("*.png")))
