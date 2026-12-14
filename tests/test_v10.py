"""Tests for v10.0.0 new tools and subsystems."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# Make the package importable when running tests directly.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from temaq_agent.tools.multiedit import MultiEditTool
from temaq_agent.tools.git import GitTool
from temaq_agent.tools.symbol import SymbolTool
from temaq_agent.tools.memory import MemoryTool, _read_all, _write_all
from temaq_agent.tools.snippet import SnippetTool, _safe_name
from temaq_agent.tokenizer import estimate_tokens, estimate_messages_tokens
from temaq_agent.checkpoint import CheckpointManager
from temaq_agent.user_config import load_config, write_initial_config
from temaq_agent.repo_map import build_repo_map
from temaq_agent.permissions import PermissionEngine


class _Ctx:
    """Minimal ToolContext stand-in for unit tests."""
    def __init__(self, workdir: Path):
        self.workdir = workdir
        self.session_id = "test"
        self.message_id = "test"
        self.agent_name = "build"
        self.permission = PermissionEngine({})
        from rich.console import Console
        self.console = Console()
        self.ask_user = lambda key, target: "once"


# -------------------- multiedit --------------------

def test_multiedit_applies_multiple_edits(tmp_path: Path):
    a = tmp_path / "a.txt"; a.write_text("hello world\n")
    b = tmp_path / "b.txt"; b.write_text("foo bar baz\n")
    tool = MultiEditTool()
    ctx = _Ctx(tmp_path)
    result = tool.execute({
        "edits": [
            {"filePath": str(a), "oldString": "hello", "newString": "goodbye"},
            {"filePath": str(b), "oldString": "bar", "newString": "qux"},
        ],
    }, ctx)
    assert result.get("ok") is True
    assert a.read_text() == "goodbye world\n"
    assert b.read_text() == "foo qux baz\n"


def test_multiedit_atomic_rollback(tmp_path: Path):
    a = tmp_path / "a.txt"; a.write_text("alpha\n")
    b = tmp_path / "b.txt"; b.write_text("beta\n")
    tool = MultiEditTool()
    ctx = _Ctx(tmp_path)
    # Second edit fails ("nonexistent" not in b.txt) -- first edit
    # should be rolled back.
    result = tool.execute({
        "edits": [
            {"filePath": str(a), "oldString": "alpha", "newString": "ALPHA"},
            {"filePath": str(b), "oldString": "nonexistent", "newString": "x"},
        ],
    }, ctx)
    assert "error" in result
    # a.txt should be unchanged.
    assert a.read_text() == "alpha\n"


def test_multiedit_empty_list():
    tool = MultiEditTool()
    result = tool.execute({"edits": []}, _Ctx(Path("/tmp")))
    assert "error" in result


# -------------------- symbol --------------------

def test_symbol_finds_python_functions(tmp_path: Path):
    src = tmp_path / "m.py"
    src.write_text(
        "def foo(x):\n"
        "    return x\n"
        "\n"
        "class Bar:\n"
        "    def method(self):\n"
        "        pass\n"
    )
    tool = SymbolTool()
    ctx = _Ctx(tmp_path)
    result = tool.execute({"name": "foo"}, ctx)
    assert result["count"] >= 1
    names = [s["name"] for s in result["symbols"]]
    assert "foo" in names


def test_symbol_no_match(tmp_path: Path):
    src = tmp_path / "m.py"
    src.write_text("def real():\n    pass\n")
    tool = SymbolTool()
    ctx = _Ctx(tmp_path)
    result = tool.execute({"name": "nonexistent_xyz"}, ctx)
    assert result["count"] == 0


# -------------------- memory --------------------

def test_memory_set_get_list_delete(tmp_path: Path, monkeypatch):
    # Redirect MEMORY_FILE to a temp location.
    from temaq_agent.tools import memory as mem_mod
    fake = tmp_path / "memory.md"
    monkeypatch.setattr(mem_mod, "MEMORY_FILE", fake)
    # Also patch the module-level reference used by _read_all / _write_all
    # (they close over the file at call time, so this works).
    tool = MemoryTool()
    # set
    r = tool.execute({"action": "set", "key": "k1", "value": "v1",
                      "tag": "test"}, _Ctx(tmp_path))
    assert r.get("ok") is True
    # get
    r = tool.execute({"action": "get", "key": "k1"}, _Ctx(tmp_path))
    assert r.get("value") == "v1"
    # list
    r = tool.execute({"action": "list"}, _Ctx(tmp_path))
    assert r["count"] == 1
    # search
    r = tool.execute({"action": "search", "query": "v1"}, _Ctx(tmp_path))
    assert r["count"] == 1
    # delete
    r = tool.execute({"action": "delete", "key": "k1"}, _Ctx(tmp_path))
    assert r.get("ok") is True
    # list again
    r = tool.execute({"action": "list"}, _Ctx(tmp_path))
    assert r["count"] == 0


# -------------------- snippet --------------------

def test_snippet_save_get_list_delete(tmp_path: Path, monkeypatch):
    from temaq_agent.tools import snippet as snip_mod
    fake_dir = tmp_path / "snippets"
    monkeypatch.setattr(snip_mod, "SNIPPETS_DIR", fake_dir)
    tool = SnippetTool()
    # save
    r = tool.execute({"action": "save", "name": "greet.py",
                      "content": "print('hi')",
                      "description": "say hi"}, _Ctx(tmp_path))
    assert r.get("ok") is True
    # get
    r = tool.execute({"action": "get", "name": "greet.py"}, _Ctx(tmp_path))
    assert "print('hi')" in r["content"]
    # list
    r = tool.execute({"action": "list"}, _Ctx(tmp_path))
    assert r["count"] == 1
    # delete
    r = tool.execute({"action": "delete", "name": "greet.py"}, _Ctx(tmp_path))
    assert r.get("ok") is True


def test_safe_name_strips_dots():
    # Leading dots are stripped; other unsafe chars become underscores.
    assert _safe_name(".hidden") == "hidden"
    # "../escape" -> "_escape" (the leading "../" becomes "_" after the
    # leading-dot strip + single-char-replacement collapse).
    assert "/" not in _safe_name("../escape")
    assert "." not in _safe_name("../escape")


# -------------------- tokenizer --------------------

def test_estimate_tokens_nonzero():
    assert estimate_tokens("hello world") > 0
    assert estimate_tokens("") == 0
    assert estimate_tokens("こんにちは世界") > 0  # CJK


def test_estimate_messages_tokens():
    msgs = [{"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"}]
    n = estimate_messages_tokens(msgs)
    assert n > 0


# -------------------- checkpoint --------------------

def test_checkpoint_snapshot_undo(tmp_path: Path):
    f = tmp_path / "x.txt"
    f.write_text("original\n")
    mgr = CheckpointManager("test_session", tmp_path, max_checkpoints=5)
    mgr.snapshot("write", ["x.txt"])
    # Modify the file.
    f.write_text("changed\n")
    # Undo.
    r = mgr.undo()
    assert r.get("ok") is True
    assert "x.txt" in r["restored"]
    assert f.read_text() == "original\n"


def test_checkpoint_undo_empty(tmp_path: Path):
    mgr = CheckpointManager("test_session2", tmp_path, max_checkpoints=5)
    r = mgr.undo()
    assert "error" in r


# -------------------- user_config --------------------

def test_load_config_defaults(tmp_path: Path, monkeypatch):
    # No config file -- should return all defaults.
    monkeypatch.setenv("TEMAQ_HOME", str(tmp_path))
    from temaq_agent import user_config as uc
    monkeypatch.setattr(uc, "TEMAQ_HOME", tmp_path)
    # Reload TEMAQ_HOME in config module too.
    from temaq_agent import config as cfg_mod
    monkeypatch.setattr(cfg_mod, "TEMAQ_HOME", tmp_path)
    cfg = load_config()
    assert cfg.llm.url == "http://127.0.0.1:8080"
    assert cfg.agent == "build"
    assert cfg.context_budget == 12000
    assert cfg.enable_checkpoints is True


def test_write_initial_config(tmp_path: Path, monkeypatch):
    from temaq_agent import user_config as uc
    monkeypatch.setattr(uc, "TEMAQ_HOME", tmp_path)
    p = write_initial_config()
    assert p.exists()
    text = p.read_text()
    assert "llm:" in text
    assert "url:" in text


# -------------------- repo_map --------------------

def test_build_repo_map_includes_files(tmp_path: Path):
    (tmp_path / "a.py").write_text("def foo():\n    pass\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("class Bar:\n    pass\n")
    text = build_repo_map(tmp_path, max_tokens=1000)
    assert "a.py" in text
    assert "foo" in text
    assert "b.py" in text


# -------------------- permissions --------------------

def test_permissions_v10_keys():
    eng = PermissionEngine({})
    # New keys should default sensibly.
    assert eng.check("multiedit", "*") == "allow"
    assert eng.check("symbol", "*") == "allow"
    assert eng.check("memory", "*") == "allow"
    assert eng.check("snippet", "*") == "allow"
    assert eng.check("git", "status") == "ask"
    assert eng.check("git_destructive", "push_force") == "ask"
    assert eng.check("overwrite", "/some/path") == "ask"


# -------------------- git --------------------

def test_git_rejects_unknown_op():
    tool = GitTool()
    ctx = _Ctx(Path("/tmp"))
    result = tool.execute({"operation": "bogus"}, ctx)
    assert "error" in result


def test_git_classifies_destructive():
    assert GitTool._classify_destructive("push", ["--force"]) == "push_force"
    assert GitTool._classify_destructive("reset", ["--hard"]) == "reset_hard"
    assert GitTool._classify_destructive("status", []) == ""
