<div align="center">

# Tema_Q-Agent

 **Agent tool for Avant-garde coding**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-9.0.0-informational.svg)](temaq_agent/__init__.py)

Tema_Q-Agent is a Claude-Code-style, terminal-based coding agent that talks to a **local, OpenAI-compatible `llama.cpp` server** instead of a cloud API. It ships with a file-editing/shell tool loop, a permission engine, session persistence, an optional Playwright-driven browser tool, and an opt-in RAG-backed security mode.

[Features](#features) •
[Installation](#installation) •
[Quick Start](#quick-start) •
[Usage](#usage) •
[Architecture](#architecture) •
[Security](#security-mode) •
[Citation](#citation) •
[License](#license)

</div>

---

## Overview

Tema_Q-Agent runs entirely against a local model served by `llama.cpp`'s OpenAI-compatible HTTP endpoint, so your code, prompts, and shell output never leave your machine. It exposes a tool-calling agent loop (read/write/edit files, run shell commands, search the web, spawn sub-agents, and more) behind a minimalist terminal UI, with a three-state permission system (`allow` / `ask` / `deny`) standing between the model and your filesystem.

## Features

- **Local-first** — talks to any `llama.cpp` server (or compatible endpoint) over a minimal OpenAI-style client; no external API keys required.
- **Two primary agents** — `build` (default, makes changes) and `plan` (read-only planning/analysis).
- **Rich tool set** — `read`, `write`, `edit`, `patch`, `bash`, `glob`, `grep`, `list`, `todo`, `question`, `webfetch`, `webgrep`, `websearch`, and `task` (sub-agent dispatch).
- **Permission engine** — every tool call is checked against a three-state (`allow`/`ask`/`deny`) policy with glob-pattern support, so destructive actions require explicit approval.
- **Sandboxed shell** — the `bash` tool is filtered against a deny-list of destructive patterns (`rm -rf /`, fork bombs, `curl | sh`, disk-device writes, firewall flushes, etc.) before execution.
- **Session persistence** — conversations are saved under `~/.temaq/sessions` and can be resumed with `--session`.
- **Minimalist or classic TUI** — a compact default terminal UI, or `--classic` for the original `rich` + `prompt_toolkit` interface.
- **Optional `--security` mode** — registers a `security_search` tool backed by a user-editable, Markdown-based RAG knowledge base (`security.md`) that the agent consults before generating or reviewing code, so it can recognize and refuse malware-like or phishing-like patterns.
- **Optional `--browser` mode** — a private (incognito), Playwright-driven Chromium tool (`navigate`, `snapshot`, `click`, `type`, `close`) that shares no cookies, credentials, or history with your main browser profile.
- **Optional `--server` mode** — launches a stdlib-only HTTP server that reproduces the terminal UI in a browser, so any device on the LAN can connect and operate the agent (see [Usage](#usage) for `--host`/`--port`).
- **Bundled sample templates** — the `read`/`edit`/`list` tools can browse and copy from a set of read-only starter HTML templates under `sample/` without ever mutating the originals.
- **Project rules** — drop an `AGENTS.md` into your workspace (or `~/.temaq/AGENTS.md` globally) to give the agent persistent project-specific instructions.

## Architecture

```
Tema_Q-Agent/
├── agent.py               # entry point (auto-installs Playwright/Chromium)
├── temaq_agent.py          # thin entry point (no Playwright bootstrap)
├── security.md             # editable RAG knowledge base for --security mode
├── temaq_agent/
│   ├── cli.py               # argparse, workspace bootstrap, runtime wiring
│   ├── config.py             # constants & env-driven configuration
│   ├── runtime.py            # agent tool-call loop
│   ├── agents.py             # built-in agent presets (build / plan)
│   ├── agents_security.py    # security-mode prompt augmentation
│   ├── llm.py                 # minimal OpenAI-compatible llama.cpp client
│   ├── http_util.py           # shared HTTP helpers for the llama.cpp client
│   ├── permissions.py         # three-state permission engine
│   ├── sandbox.py             # destructive shell-command filter
│   ├── security_rag.py        # security.md indexer / retriever
│   ├── session.py             # session persistence
│   ├── subagent.py            # sub-agent (task tool) dispatch
│   ├── rules.py               # AGENTS.md project-rule loader
│   ├── thinking.py            # strips model-emitted reasoning from visible output
│   ├── cui.py / cui_fix.py    # terminal UI implementations
│   ├── sample/                 # bundled read-only HTML templates (used by read/edit/list tools)
│   ├── tools/                  # individual tool implementations (incl. browser.py, security_search.py)
│   └── web/                    # HTTP server + browser-based CUI for --server mode
├── scripts/                # smoke / visual-check scripts
└── tests/                  # unit tests + mock llama.cpp server
```

## Installation

### Prerequisites

- Python 3.9+
- A running [`llama.cpp`](https://github.com/ggerganov/llama.cpp) server exposing an OpenAI-compatible endpoint (default: `http://127.0.0.1:8080`)

### Steps

```bash
git clone https://github.com/ek15072809/Tema_Q-Agent.git
cd Tema_Q-Agent
pip install -r requirements.txt
```

The `--browser` flag requires Playwright:

```bash
pip install playwright
playwright install chromium
```

When launched from agent.py, the installation of playwright and chromium, and the activation of the UI display will be applied.

> Running `agent.py` directly will attempt to install Playwright and Chromium automatically the first time it starts.

## Quick Start

1. Start your local `llama.cpp` server:

   ```bash
   ./llama-server -m /path/to/your-model.gguf --host 127.0.0.1 --port 8080
   ```

2. Launch the agent from your project directory:

   ```bash
   python agent.py
   ```

3. Or run a single non-interactive prompt:

   ```bash
   python agent.py --prompt "Summarize the structure of this repository"
   ```

## Usage

```
usage: Tema_Q-Agent [-h] [--agent {build,plan}] [--model MODEL] [--url URL]
                     [--prompt PROMPT] [--session SESSION] [--auto]
                     [--max-steps MAX_STEPS] [--timeout TIMEOUT]
                     [--workspace WORKSPACE] [--classic] [--security]
                     [--browser] [--server] [--host HOST] [--port PORT]
                     [--version]
```

| Flag | Description |
|---|---|
| `--agent {build,plan}` | Primary agent to start with (default: `build`) |
| `--model MODEL` | Model id sent to the llama.cpp server |
| `--url URL` | llama.cpp server URL (default: `http://127.0.0.1:8080`) |
| `--prompt PROMPT` | Run a single prompt non-interactively |
| `--session SESSION` | Resume a previous session by id |
| `--auto` | Auto-approve non-`deny` permissions |
| `--max-steps N` | Override the agent's max tool-call steps |
| `--timeout N` | LLM request timeout in seconds (default: 900) |
| `--workspace DIR` | Workspace directory (default: `./workspace`) |
| `--classic` | Use the original `TemaQCUI` instead of the default minimalist TUI |
| `--security` | Enable security mode (see [below](#security-mode)) |
| `--browser` | Enable the sandboxed Playwright browser tool |
| `--server` | Launch a web server instead of the terminal CUI, so any device on the LAN can operate the agent from a browser |
| `--host HOST` | Bind address for `--server` mode (default: `0.0.0.0`) |
| `--port PORT` | TCP port for `--server` mode (default: `8765`) |
| `--version` | Print the version and exit |

Configuration can also be supplied via environment variables, including `LLAMA_CPP_URL`, `TEMAQ_MODEL`, `TEMAQ_LLM_TIMEOUT`, `TEMAQ_HOME`, `TEMAQ_WORKSPACE`, and `TEMAQ_MAX_STEPS`.

## Security Mode

Passing `--security` registers an additional `security_search` tool backed by a user-editable, plain-Markdown knowledge base (`~/.temaq/security.md`). Unlike a generic secure-coding guide, this file is meant to document what a general-purpose LLM typically lacks context on:

1. The structure of real malware, so the agent can recognize and strip virus-like patterns from code it generates or reviews.
2. The structure of phishing pages and scam sites, so the agent can detect and refuse to generate them.
3. The deep technical mechanism behind vulnerability classes, so the agent understands *why* a pattern is exploitable rather than following a simple denylist.

The system prompt instructs the agent to consult this knowledge base before writing or modifying code. The file is freely editable — add real cases, environment-specific notes, or preferred code examples, and the built-in indexer will pick them up automatically (it splits content by Markdown headers and fenced code blocks).

## Testing

```bash
pip install pytest
pytest tests/
```

`tests/mock_llama_server.py` provides a lightweight mock of the llama.cpp OpenAI-compatible endpoint for running tests without a real model server.

## Contributing

Issues and pull requests are welcome. Please open an issue first to discuss significant changes.

## Citation

If you use Tema_Q-Agent in your research or projects, please cite it as:

```bibtex
@software{temaq_agent2026,
  author  = {ek15072809},
  title   = {Tema_Q-Agent: A Single-Purpose, Local-First AI Coding Agent Powered by llama.cpp},
  year    = {2026},
  url     = {https://github.com/ek15072809/Tema_Q-Agent},
  version = {9.0.0}
}
```

## License

This project is licensed under the [MIT License](LICENSE).

## Disclaimer

Tema_Q-Agent grants a locally running LLM the ability to read, write, and execute commands on your machine. Review the [permission engine](temaq_agent/permissions.py) and [sandbox filters](temaq_agent/sandbox.py) before use, run it in an isolated environment when possible, and always inspect model-generated shell commands before approving them.

## Author

**ek15072809**
