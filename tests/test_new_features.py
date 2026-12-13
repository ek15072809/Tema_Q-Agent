"""v19.2.0 native pytest coverage: settings, attachments, prompts,
fallback-once, sensitive workspace, diff preview, clipping, doctor, web."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from temaq_agent.agents import (
    BUILD_AGENT_PROMPT, GENERAL_SUBAGENT_PROMPT, PLAN_AGENT_PROMPT,
    EXPLORE_SUBAGENT_PROMPT, LANGUAGE_RULE,
)
from temaq_agent.cli import _is_root_like_directory
from temaq_agent.cui_fix import clip_cells
from temaq_agent.diff_preview import build_diff_preview
from temaq_agent.llm import LLMClientWithFallback, LlamaCppClient
from temaq_agent.permissions import PermissionEngine
from temaq_agent.tools import default_tools


BASELINE = {"BUILD": 7218, "PLAN": 4635, "GENERAL": 4831, "EXPLORE": 3530}


def test_prompts_weakly_compressed_language_kept():
    now = {"BUILD": BUILD_AGENT_PROMPT, "PLAN": PLAN_AGENT_PROMPT,
           "GENERAL": GENERAL_SUBAGENT_PROMPT, "EXPLORE": EXPLORE_SUBAGENT_PROMPT}
    for name, prompt in now.items():
        assert len(prompt) < BASELINE[name], (name, len(prompt))
        # Obvious-duplicate removal only: HTML rule still always present
        # (no task-based prompt switching), language rule intact.
    assert LANGUAGE_RULE in BUILD_AGENT_PROMPT
    assert "Tailwind" in BUILD_AGENT_PROMPT
    assert "envinfo" in BUILD_AGENT_PROMPT.lower()


def test_envinfo_tool(tmp_path):
    ctx = SimpleNamespace(workdir=tmp_path)
    out = default_tools()["envinfo"].execute({}, ctx)
    assert out["workspace"] == str(tmp_path)
    assert "python" in out and "os" in out and "shell" in out


def _ctx(tmp_path, pdf=False, img=False):
    return SimpleNamespace(
        workdir=tmp_path, permission=PermissionEngine({}),
        session_id="t", message_id="m", agent_name="build",
        console=None, ask_user=lambda k, t: "once",
        enable_pdf_input=pdf, enable_image_input=img, language="auto")


def _make_pdf(path: Path):
    stream = b"BT (Hello PDF) Tj ET"
    path.write_bytes(
        b"%PDF-1.4\n1 0 obj<</Length " + str(len(stream)).encode()
        + b">>stream\n" + stream + b"\nendstream endobj\n")


def test_pdf_gate_and_extract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # read tool resolves relative to cwd
    _make_pdf(tmp_path / "a.pdf")
    tool = default_tools()["read"]
    off = tool.execute({"filePath": "a.pdf"}, _ctx(tmp_path, pdf=False))
    assert "disabled" in off["error"]
    on = tool.execute({"filePath": "a.pdf"}, _ctx(tmp_path, pdf=True))
    assert "Hello PDF" in on["content"]


def test_image_gate_and_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
           + struct.pack(">II", 2, 3) + b"\x08\x02\x00\x00\x00" + b"xxxx")
    (tmp_path / "a.png").write_bytes(png)
    tool = default_tools()["read"]
    off = tool.execute({"filePath": "a.png"}, _ctx(tmp_path, img=False))
    assert "disabled" in off["error"]
    on = tool.execute({"filePath": "a.png"}, _ctx(tmp_path, img=True))
    assert on["_image_path"] == "a.png"
    assert "2x3" in on["content"]


class _FakeClient:
    def __init__(self, fail=False):
        self._fail = fail
        self.calls = 0
        self.base_url = "http://fake"
        self.model = "fake-model"
        self.timeout = 1

    def chat(self, messages, tools=None, temperature=0.4, max_tokens=1024):
        self.calls += 1
        if self._fail:
            raise RuntimeError("cannot reach llama.cpp server")
        return {"choices": [{"message": {"content": "ok"}}]}

    def ping(self):
        return not self._fail

    def interrupt(self):
        pass


def test_fallback_notice_once_per_turn():
    notices = []
    primary = _FakeClient(fail=True)
    backup = _FakeClient()
    wrapped = LLMClientWithFallback(
        primary, [backup],
        on_fallback=lambda i, u, e: notices.append(i))
    wrapped.chat([{"role": "user", "content": "hi"}])
    wrapped.chat([{"role": "user", "content": "again"}])
    assert len(notices) == 1
    assert backup.calls == 2 and primary.calls == 1  # sticky in-turn
    wrapped.begin_turn()
    wrapped.chat([{"role": "user", "content": "next turn"}])
    assert len(notices) == 2 and primary.calls == 2


def test_sensitive_directory_detection():
    home = Path.home()
    assert _is_root_like_directory(home)
    assert _is_root_like_directory(home / "Downloads")
    assert _is_root_like_directory(home / "ダウンロード")
    assert _is_root_like_directory(home.parent)
    assert not _is_root_like_directory(home / "my-project")


def test_settings_roundtrip(tmp_path, monkeypatch):
    from temaq_agent import user_config as uc
    from temaq_agent import settings_store as ss
    monkeypatch.setattr(uc, "TEMAQ_HOME", tmp_path)
    ss.save_updates({"language": "ja", "enable_pdf_input": False,
                     "llm.model": "my-model"})
    s = ss.AppSettings.load()
    assert s.language == "ja" and s.enable_pdf_input is False
    assert s.llm_model == "my-model"
    with pytest.raises(ValueError):
        ss.save_updates({"nope": 1})
    with pytest.raises(ValueError):
        ss.save_updates({"language": "xx"})
    with pytest.raises(ValueError):
        ss.save_updates({"workspace": str(Path.home() / "Downloads")})


def test_diff_preview_write_edit(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    d = build_diff_preview("write", {"filePath": "a.txt",
                                     "content": "one\n2\n"}, tmp_path)
    assert "-two" in d and "+2" in d
    d2 = build_diff_preview("edit", {"filePath": "a.txt", "oldString": "two",
                                     "newString": "TWO"}, tmp_path)
    assert "+TWO" in d2


def test_clip_cells_cjk():
    from rich.cells import cell_len
    out = clip_cells("cwd: C:\\Users\\ユーザー名\\ダウンロード\\とても長いパス", 12, middle=True)
    assert cell_len(out) <= 12 and "..." in out
    out2 = clip_cells("あ" * 10, 10)
    assert cell_len(out2) <= 10


def test_doctor_report(tmp_path, monkeypatch):
    from temaq_agent import user_config as uc
    from temaq_agent.doctor import run_doctor, format_report
    monkeypatch.setattr(uc, "TEMAQ_HOME", tmp_path)
    client = LlamaCppClient("http://127.0.0.1:9", "m")
    checks = run_doctor(workspace=tmp_path, client=client)
    text = format_report(checks)
    assert "llm-server" in text and "doctor:" in text


def test_web_page_cli_layout():
    from temaq_agent.web.page import render_page
    html = render_page("127.0.0.1", 8765)
    assert "<textarea" in html
    for cmd in ("/cost", "/undo", "/diff", "/mcp", "/memory", "/snippet",
                "/checkpoint", "/repomap", "/skills", "/doctor", "/settings"):
        assert cmd in html, cmd
    assert 'id="drawer-settings"' in html
    assert 'id="drawer-sessions"' in html
    assert 'id="drawer-files"' in html
    assert "__SLASH_JSON__" not in html


def test_runtime_refresh_language_and_attachments(tmp_path, monkeypatch):
    from temaq_agent import session as session_mod
    from temaq_agent.agents import builtin_agents
    from temaq_agent.runtime import AgentRuntime
    from temaq_agent.session import Session
    # Keep session files inside the temp dir.
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions", raising=False)
    ag = builtin_agents()["build"]
    sess = Session.new("build", tmp_path)
    rt = AgentRuntime(agent=ag, client=_FakeClient(), session=sess,
                      registry=default_tools(), workspace=tmp_path,
                      language="ja", enable_pdf_input=True)
    assert "RESPONSE LANGUAGE" in rt.full_system
    assert "ATTACHMENTS" in rt.full_system
    rt.enable_pdf_input = False
    rt.language = "auto"
    rt.refresh_system_prompt()
    assert "ATTACHMENTS" not in rt.full_system
    assert "RESPONSE LANGUAGE" not in rt.full_system
    # Short env line only; details via envinfo tool.
    assert "workspace:" in rt.full_system
    assert "install mode:" not in rt.full_system


def test_slash_completer(tmp_path):
    from types import SimpleNamespace as NS
    from temaq_agent.cui_fix import SlashCompleter
    comp = SlashCompleter(workspace_provider=lambda: tmp_path)
    _val = lambda c: getattr(c, "text", None) or getattr(c, "value", "")
    hits = [_val(c) for c in comp.get_completions(
        NS(text_before_cursor="/co"), None)]
    assert "/compact" in hits and "/cost" in hits
    hits_all = [_val(c) for c in comp.get_completions(
        NS(text_before_cursor="/"), None)]
    assert len(hits_all) >= 20
    assert list(comp.get_completions(NS(text_before_cursor="/co x"), None)) == []


def test_turn_stats_line(tmp_path, monkeypatch):
    import io as _io
    from rich.console import Console as _Console
    from temaq_agent import session as session_mod
    from temaq_agent.agents import builtin_agents
    from temaq_agent.config import SESSION_STATS
    from temaq_agent.runtime import AgentRuntime
    from temaq_agent.session import Session
    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions", raising=False)
    ag = builtin_agents()["build"]
    sess = Session.new("build", tmp_path)
    rt = AgentRuntime(agent=ag, client=_FakeClient(), session=sess,
                      registry=default_tools(), workspace=tmp_path)
    saved = dict(SESSION_STATS)
    try:
        SESSION_STATS["tokens_in"] = 5000
        SESSION_STATS["tokens_out"] = 1200
        buf = _io.StringIO()
        console = _Console(file=buf, width=140, legacy_windows=False)
        rt._finish_turn_stats(console, llm_seconds=2.0,
                              tok_in0=4200, tok_out0=1000)
        out = buf.getvalue()
        assert "t/s" in out and "fake-model" in out
        assert "turn:" in out and "800" in out and "200" in out
        assert SESSION_STATS["last_turn_tps"] == 100.0
    finally:
        SESSION_STATS.clear()
        SESSION_STATS.update(saved)


def test_llm_decides_output_language(tmp_path, monkeypatch):
    import io as _io
    from rich.console import Console as _Console
    from temaq_agent import session as session_mod
    from temaq_agent.agents import builtin_agents
    from temaq_agent.runtime import AgentRuntime
    from temaq_agent.session import Session

    class _CapClient:
        model = "m"
        base_url = "http://x"
        timeout = 1

        def __init__(self):
            self.captured = None

        def chat_stream(self, messages, tools=None, temperature=0.4, max_tokens=1024):
            self.captured = messages
            yield {"content": "Hello world", "tool_calls": []}

        def ping(self):
            return True

        def interrupt(self):
            pass

    monkeypatch.setattr(session_mod, "SESSIONS_DIR", tmp_path / "sessions", raising=False)
    ag = builtin_agents()["build"]
    sess = Session.new("build", tmp_path)
    # The runtime must NOT guess/inject an output language: the model
    # decides from the LANGUAGE_RULE (named translation target first).
    # The setting is only a preference block in the system prompt.
    rt = AgentRuntime(agent=ag, client=_CapClient(), session=sess,
                      registry=default_tools(), workspace=tmp_path,
                      language="ja", auto_mode=True)
    buf = _io.StringIO()
    rt.step("次の文章を英語に翻訳してください：こんにちは世界",
            _Console(file=buf, width=120, legacy_windows=False))
    contents = [str(m.get("content", "")) for m in (rt.client.captured or [])]
    assert not any("OUTPUT_LANGUAGE" in c or "RESPOND_IN_LANGUAGE" in c
                   for c in contents)
    system = contents[0] if contents else ""
    assert "Decide the output language YOURSELF" in system
    assert "translate into" in system
    assert "Preferred response language: Japanese" in system


def test_web_page_slash_candidates_and_mobile_fit():
    from temaq_agent.web.page import render_page
    html = render_page("127.0.0.1", 8765)
    assert "fitFontToViewport" in html
    assert 'fetch("/skills")' in html
    assert "showAutocomplete" in html
