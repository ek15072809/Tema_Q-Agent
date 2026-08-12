"""Single-page HTML/CSS/JS for the web CUI.

This module exports one function, :func:`render_page`, which returns
the complete HTML document served at ``GET /``.  The page is
self-contained -- no external CSS or JS -- so it works on any device
that can reach the server, including a phone on the LAN.

Layout overview
---------------

::

    +-------------------------------------------------------+
    |  status bar: clients | char-width | server-url        |
    +-------------------------------------------------------+
    |                                                       |
    |   <output>  (terminal area, scrollable)               |
    |                                                       |
    |   ...                                                 |
    |                                                       |
    |   <spinner-line>  (only while agent is busy)          |
    |                                                       |
    +-------------------------------------------------------+
    |  /help for shortcuts                                  |
    |  > [input field                            ] [Send]   |
    +-------------------------------------------------------+
    |  <permission banner>  (only when ask_user is active)  |
    +-------------------------------------------------------+

Responsive design
-----------------

Two breakpoints:

* **Wide** (>= 720px viewport): centered terminal column at 980px
  max-width, 14px monospace font, comfortable padding.

* **Narrow** (< 720px, i.e. portrait phones): full-width terminal,
  12px monospace font, reduced padding, single-column layout (the
  welcome panel's two-column grid collapses via ``overflow-x: auto``
  on the panel itself so its box-drawing characters stay aligned
  without forcing a page-level horizontal scrollbar).

The page **never** has a horizontal scrollbar on ``body``.  Any
wide content (e.g. a long table) scrolls horizontally inside its
own container via ``overflow-x: auto``.
"""
from __future__ import annotations

from .. import __version__


def render_page(host: str, port: int, char_width: int = 100) -> str:
    """Return the full HTML document as a string.

    The template is written with ``{{`` / ``}}`` as literal CSS/JS
    braces (they would conflict with ``str.format``) and
    ``__PLACEHOLDER__`` tokens for substituted values.  Substitution
    is done with ``str.replace`` so the brace escapes are also
    collapsed back to single braces.
    """
    return (_TEMPLATE
            .replace("__VERSION__", str(__version__))
            .replace("__HOST__", str(host))
            .replace("__PORT__", str(port))
            .replace("__INITIAL_CHAR_WIDTH__", str(char_width))
            .replace("{{", "{")
            .replace("}}", "}"))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#1e1e2e">
<title>Tema_Q-Agent v__VERSION__</title>
<style>
/* ---------- Reset ---------- */
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  height: 100%; width: 100%;
  overflow-x: hidden;            /* MANDATORY: no horizontal scroll on page */
  background: #1e1e2e;
  color: #d0d0d0;
  font-family: "SFMono-Regular", "JetBrains Mono", "Cascadia Code",
               "Menlo", "Consolas", "Liberation Mono", "Noto Sans Mono CJK JP",
               monospace;
  -webkit-text-size-adjust: 100%;
  -webkit-font-smoothing: antialiased;
}}

/* ---------- Layout ---------- */
#app {{
  display: flex;
  flex-direction: column;
  height: 100vh;
  height: 100dvh;                /* mobile-safe viewport unit */
  width: 100vw;
  max-width: 100%;
}}

#status-bar {{
  flex: 0 0 auto;
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 6px 12px;
  background: #181825;
  border-bottom: 1px solid #313244;
  font-size: 12px;
  color: #888ca0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
#status-bar .pill {{
  display: inline-block;
  padding: 1px 8px;
  border-radius: 4px;
  background: #313244;
  color: #cdd6f4;
  font-size: 11px;
}}
#status-bar .spacer {{ flex: 1; }}

/* ---------- Terminal output ---------- */
#terminal {{
  flex: 1 1 auto;
  overflow-y: auto;
  overflow-x: hidden;            /* page-level: never horizontal */
  padding: 8px 12px 12px 12px;
  font-size: 14px;
  line-height: 1.42;
  word-break: break-word;
  -webkit-overflow-scrolling: touch;
}}
#terminal pre {{
  /* rich output uses \n line breaks; we keep them via white-space */
  margin: 0;
  white-space: pre-wrap;        /* wrap long lines, preserve \n */
  word-break: break-word;
  overflow-wrap: anywhere;
  font-family: inherit;
  font-size: inherit;
  line-height: inherit;
}}
/* Inner blocks (tables, panels) may need their own horizontal scroll
   to keep box-drawing characters aligned.  We allow it *inside* the
   block without breaking the page. */
#terminal .panel-block,
#terminal .table-block {{
  overflow-x: auto;
  overflow-y: hidden;
  margin: 4px 0;
}}
#terminal .spinner-line {{
  color: #56B6C2;
  font-weight: bold;
  padding: 2px 0 6px 0;
  white-space: pre-wrap;
  word-break: break-word;
}}
#terminal .user-msg {{
  color: #ffffff;
  background: #303030;
  font-weight: bold;
  padding: 0 4px;
  white-space: pre-wrap;
  word-break: break-word;
}}

/* ---------- Footer / input ---------- */
#footer {{
  flex: 0 0 auto;
  border-top: 1px solid #313244;
  background: #181825;
  padding: 6px 12px 8px 12px;
}}
#footer .hint {{
  font-size: 11px;
  color: #6c7086;
  margin-bottom: 4px;
}}
#input-row {{
  display: flex;
  align-items: center;
  gap: 8px;
}}
#input-row .prompt-glyph {{
  color: #56B6C2;
  font-weight: bold;
  font-size: 14px;
  flex: 0 0 auto;
}}
#input-field {{
  flex: 1 1 auto;
  min-width: 0;
  background: #1e1e2e;
  border: 1px solid #313244;
  border-radius: 4px;
  color: #cdd6f4;
  font-family: inherit;
  font-size: 14px;
  padding: 6px 8px;
  outline: none;
}}
#input-field:disabled {{
  background: #181825;
  color: #6c7086;
  cursor: not-allowed;
}}
#input-field:focus {{ border-color: #56B6C2; }}
#send-btn {{
  flex: 0 0 auto;
  background: #56B6C2;
  color: #1e1e2e;
  border: none;
  border-radius: 4px;
  font-family: inherit;
  font-size: 13px;
  font-weight: bold;
  padding: 7px 14px;
  cursor: pointer;
}}
#send-btn:disabled {{
  background: #313244;
  color: #6c7086;
  cursor: not-allowed;
}}
#stop-btn {{
  flex: 0 0 auto;
  background: #f38ba8;
  color: #1e1e2e;
  border: none;
  border-radius: 4px;
  font-family: inherit;
  font-size: 13px;
  font-weight: bold;
  padding: 7px 14px;
  cursor: pointer;
  display: none;            /* v7.0.0: only shown while agent is busy */
}}
#stop-btn.visible {{ display: inline-block; }}
#stop-btn:disabled {{
  background: #313244;
  color: #6c7086;
  cursor: not-allowed;
}}

/* ---------- Permission banner ---------- */
#permission {{
  display: none;
  flex: 0 0 auto;
  background: #313244;
  border-top: 1px solid #f9e2af;
  padding: 8px 12px;
}}
#permission.visible {{ display: block; }}
#permission .perm-title {{
  color: #f9e2af;
  font-weight: bold;
  margin-bottom: 4px;
  font-size: 13px;
}}
#permission .perm-target {{
  color: #cdd6f4;
  font-size: 12px;
  margin-bottom: 6px;
  word-break: break-all;
}}
#permission .perm-buttons {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}}
#permission .perm-buttons button {{
  flex: 1 1 auto;
  min-width: 90px;
  padding: 6px 10px;
  border: 1px solid #45475a;
  background: #1e1e2e;
  color: #cdd6f4;
  border-radius: 4px;
  font-family: inherit;
  font-size: 12px;
  cursor: pointer;
}}
#permission .perm-buttons button.allow-all {{ border-color: #a6e3a1; color: #a6e3a1; }}
#permission .perm-buttons button.reject   {{ border-color: #f38ba8; color: #f38ba8; }}

/* ---------- Autocomplete dropdown ---------- */
#autocomplete {{
  display: none;
  position: absolute;
  background: #1e1e2e;
  border: 1px solid #313244;
  border-radius: 4px;
  max-height: 200px;
  overflow-y: auto;
  z-index: 10;
  font-size: 13px;
  min-width: 240px;
}}
#autocomplete .ac-item {{
  padding: 4px 10px;
  cursor: pointer;
  color: #cdd6f4;
  white-space: nowrap;
}}
#autocomplete .ac-item .ac-cmd   {{ color: #56B6C2; font-weight: bold; margin-right: 8px; }}
#autocomplete .ac-item .ac-desc  {{ color: #6c7086; }}
#autocomplete .ac-item:hover,
#autocomplete .ac-item.selected  {{ background: #313244; }}

/* ---------- Session-ended banner ---------- */
#bye-banner {{
  display: none;
  position: fixed;
  top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  background: #181825;
  border: 1px solid #f38ba8;
  border-radius: 8px;
  padding: 20px 30px;
  text-align: center;
  color: #f38ba8;
  font-weight: bold;
  z-index: 100;
}}
#bye-banner.visible {{ display: block; }}

/* ---------- Mobile / portrait ---------- */
@media (max-width: 720px) {{
  #terminal {{ font-size: 12px; padding: 6px 8px 10px 8px; line-height: 1.4; }}
  #footer   {{ padding: 5px 8px 7px 8px; }}
  #input-field, #send-btn {{ font-size: 13px; }}
  #status-bar {{ font-size: 11px; padding: 5px 8px; gap: 8px; }}
  #status-bar .pill {{ font-size: 10px; padding: 1px 6px; }}
  #permission .perm-buttons button {{ min-width: 70px; font-size: 11px; padding: 5px 8px; }}
}}

/* Very narrow (small phones): drop the font further */
@media (max-width: 380px) {{
  #terminal {{ font-size: 11px; }}
  #input-field, #send-btn {{ font-size: 12px; }}
}}

/* Landscape phones -- still treat as narrow */
@media (orientation: landscape) and (max-height: 500px) {{
  #terminal {{ font-size: 12px; }}
}}

/* ---------- Scrollbar styling ---------- */
#terminal::-webkit-scrollbar,
#autocomplete::-webkit-scrollbar {{ width: 8px; height: 8px; }}
#terminal::-webkit-scrollbar-track,
#autocomplete::-webkit-scrollbar-track {{ background: #181825; }}
#terminal::-webkit-scrollbar-thumb,
#autocomplete::-webkit-scrollbar-thumb {{ background: #45475a; border-radius: 4px; }}
#terminal::-webkit-scrollbar-thumb:hover,
#autocomplete::-webkit-scrollbar-thumb:hover {{ background: #585b70; }}
</style>
</head>
<body>
<div id="app">
  <div id="status-bar">
    <span class="pill">Tema_Q-Agent v__VERSION__</span>
    <span id="status-clients">clients: 0</span>
    <span id="status-width">cols: __INITIAL_CHAR_WIDTH__</span>
    <span class="spacer"></span>
    <span id="status-state">idle</span>
  </div>

  <div id="terminal" tabindex="0">
    <pre id="output"></pre>
    <div id="spinner" class="spinner-line" style="display:none"></div>
  </div>

  <div id="permission">
    <div class="perm-title">! permission required</div>
    <div class="perm-target" id="perm-target"></div>
    <div class="perm-buttons">
      <button data-choice="1">1) allow once</button>
      <button data-choice="2">2) always allow (rule)</button>
      <button data-choice="3" class="allow-all">3) allow ALL</button>
      <button data-choice="4" class="reject">4) reject</button>
    </div>
  </div>

  <div id="footer">
    <div class="hint">/help for shortcuts &middot; Enter to send &middot; Shift+Enter for newline</div>
    <div id="input-row">
      <span class="prompt-glyph">&gt;</span>
      <input id="input-field" type="text" autocomplete="off" autocapitalize="off"
             autocorrect="off" spellcheck="false" placeholder="Type a message or /command...">
      <button id="send-btn">Send</button>
      <button id="stop-btn">Stop</button>
    </div>
    <div id="autocomplete"></div>
  </div>
</div>

<div id="bye-banner">session ended</div>

<script>
"use strict";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const SLASH_COMMANDS = [
  {{cmd: "/help",     desc: "show available commands"}},
  {{cmd: "/exit",     desc: "quit (also /quit, /q)"}},
  {{cmd: "/quit",     desc: "quit"}},
  {{cmd: "/q",        desc: "quit"}},
  {{cmd: "/new",      desc: "clear conversation and start a new session"}},
  {{cmd: "/clear",    desc: "alias for /new"}},
  {{cmd: "/sessions", desc: "list saved sessions"}},
  {{cmd: "/resume",   desc: "resume a session by id"}},
  {{cmd: "/compact",  desc: "summarize older messages to free context"}},
  {{cmd: "/agent",    desc: "switch active agent (build | plan)"}},
  {{cmd: "/tools",    desc: "list tools available to the current agent"}},
  {{cmd: "/rules",    desc: "show loaded project rules"}},
  {{cmd: "/save",     desc: "force-save the current session"}},
  {{cmd: "/export",   desc: "export current session to markdown"}},
  {{cmd: "/history",  desc: "show this session's conversation history"}},
  {{cmd: "/models",   desc: "show configured model + server status"}},
  {{cmd: "/workspace",desc: "show / open the workspace directory"}},
  {{cmd: "/auto",     desc: "toggle auto-approve-all mode on/off"}},
  {{cmd: "/about",    desc: "print version & config"}}
];

const SPINNER_FRAMES = ["\u00B7", "\u273B", "\u273D", "\u2736", "\u2722"];
const SPINNER_WORDS = [
  "Accomplishing","Actioning","Actualizing","Architecting","Baking","Beaming",
  "Bootstrapping","Brewing","Calculating","Catalyzing","Cerebrating","Channeling",
  "Churning","Cogitating","Composing","Computing","Concocting","Considering",
  "Contemplating","Cooking","Crafting","Creating","Crunching","Crystallizing",
  "Deciphering","Deliberating","Determining","Elucidating","Forging","Generating",
  "Harmonizing","Hatching","Ideating","Imagining","Incubating","Inferring",
  "Manifesting","Meandering","Mulling","Musing","Orchestrating","Pondering",
  "Processing","Reasoning","Reflecting","Reticulating","Ruminating","Sketching",
  "Synthesizing","Tempering","Thinking","Tinkering","Weaving","Working"
];

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------
const $output      = document.getElementById("output");
const $terminal    = document.getElementById("terminal");
const $spinner     = document.getElementById("spinner");
const $input       = document.getElementById("input-field");
const $send        = document.getElementById("send-btn");
const $stop        = document.getElementById("stop-btn");
const $permission  = document.getElementById("permission");
const $permTarget  = document.getElementById("perm-target");
const $permButtons = document.querySelectorAll("#permission .perm-buttons button");
const $statusState = document.getElementById("status-state");
const $statusClients = document.getElementById("status-clients");
const $statusWidth = document.getElementById("status-width");
const $byeBanner   = document.getElementById("bye-banner");
const $autocomplete = document.getElementById("autocomplete");

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let busy = false;             // agent is processing
let spinnerActive = false;    // spinner animation running
let spinnerLabel = null;      // null = rotate words; string = fixed
let spinnerTimer = null;
let spinnerFrameIdx = 0;
let spinnerWordIdx = 0;
let spinnerStartTime = 0;     // v6.0.1: renamed from `spinnerStart` to avoid
                              //          clash with the spinnerStart() function
let acSelected = -1;
let acItems = [];

// ---------------------------------------------------------------------------
// Char-width detection (for responsive Console sizing)
// ---------------------------------------------------------------------------
function getCharWidth() {{
  // Measure how many monospace columns fit in the terminal viewport.
  // We create a 100-char test string and divide.
  const test = document.createElement("span");
  test.style.cssText = "font-family: inherit; font-size: " +
                       getComputedStyle($terminal).fontSize +
                       "; visibility: hidden; position: absolute; " +
                       "white-space: pre;";
  test.textContent = "M".repeat(100);
  document.body.appendChild(test);
  const w100 = test.getBoundingClientRect().width;
  document.body.removeChild(test);
  if (!w100) return 80;
  const charPx = w100 / 100;
  // Use the terminal's client width minus padding (8px each side at
  // desktop, 8px at mobile).
  const padding = 24;  // a bit of slack
  const avail = $terminal.clientWidth - padding;
  let cols = Math.floor(avail / charPx);
  if (cols < 30) cols = 30;
  if (cols > 200) cols = 200;
  return cols;
}}

function reportWidth() {{
  const w = getCharWidth();
  $statusWidth.textContent = "cols: " + w;
  fetch("/resize", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ width: w }})
  }}).catch(() => {{}});
}}

// ---------------------------------------------------------------------------
// v6.0.1 / v6.1.0: Dynamic font scaling -- keep the WELCOME PANEL inside
// the viewport width.
//
// On a portrait phone the welcome panel's box-drawing characters can be
// wider than the visible terminal area, which would either (a) trigger a
// horizontal scrollbar inside the terminal or (b) wrap and break the
// panel's visual alignment.  We prevent this by *shrinking* the
// terminal font-size until the panel's longest line fits inside the
// terminal's clientWidth, then re-measuring the new column count and
// telling the server to resize its rich.Console so all future panels
// come out at the new (smaller) width.  The minimum font size is 8px
// so text stays readable even on a tiny screen.
//
// v6.1.0: this function now ONLY measures the welcome panel (the
// bordered box that contains "Ready to work.").  Long assistant output
// (code blocks, prose, etc.) is NOT measured -- it should wrap or
// scroll inside the terminal area, not shrink the font.  We identify
// the welcome panel by looking for the first <span> child of $output
// whose text contains a box-drawing border character (U+2500-257F).
// Once the user submits their first message, the welcome panel is
// cleared and this function becomes a no-op.
// ---------------------------------------------------------------------------
const MIN_FONT_PX = 8;
const MAX_FONT_PX = 18;   // also a sane upper bound (prevents runaway growth)
let lastAppliedFontPx = 0;

function _findWelcomePanelSpan() {{
  // Walk every direct child of $output and return the first one whose
  // text contains a box-drawing character (the welcome panel border).
  // Returns null if no such span exists (e.g. the panel has been
  // cleared, or the output is plain assistant prose with no borders).
  for (const child of $output.children) {{
    const txt = child.textContent || "";
    for (let i = 0; i < txt.length; i++) {{
      const cp = txt.charCodeAt(i);
      if (cp >= 0x2500 && cp <= 0x257F) {{
        return child;
      }}
    }}
  }}
  return null;
}}

function fitFontToViewport() {{
  // v6.1.0: only fit the welcome panel, not arbitrary output.
  const panel = _findWelcomePanelSpan();
  if (!panel) return;

  const containerWidth = $terminal.clientWidth;
  // Measure the panel's natural unwrapped width (i.e. the width it
  // would have if no line wrapping happened).  We do this by cloning
  // the panel into a hidden <pre> with white-space:pre and reading
  // its scrollWidth -- safer than mutating $output's own white-space
  // because the panel may be a complex nested structure.
  const probe = document.createElement("pre");
  probe.style.cssText =
    "font-family: inherit; font-size: " + getComputedStyle($terminal).fontSize +
    "; visibility: hidden; position: absolute; white-space: pre; " +
    "margin: 0; padding: 0; pointer-events: none; z-index: -1;";
  probe.appendChild(panel.cloneNode(true));
  document.body.appendChild(probe);
  const naturalWidth = probe.scrollWidth;
  document.body.removeChild(probe);

  // Read the current font size (in px).
  const cs = getComputedStyle($terminal);
  let fontPx = parseFloat(cs.fontSize);
  if (!fontPx || isNaN(fontPx)) fontPx = 14;

  // If the panel already fits and we haven't been shrunk before,
  // there's nothing to do.  If we've been shrunk before, try to grow
  // back up so a subsequent render at the same width doesn't stay
  // artificially tiny.
  if (naturalWidth <= containerWidth) {{
    if (lastAppliedFontPx > 0 && fontPx < MAX_FONT_PX) {{
      const candidate = Math.min(MAX_FONT_PX, fontPx + 1);
      if (candidate !== fontPx) {{
        $terminal.style.fontSize = candidate + "px";
        lastAppliedFontPx = candidate;
        reportWidth();
      }}
    }}
    return;
  }}

  // Panel is wider than the viewport -- shrink the font until it
  // fits or we hit the minimum.
  let safety = 64;
  while (safety-- > 0) {{
    const cs2 = getComputedStyle($terminal);
    fontPx = parseFloat(cs2.fontSize);
    if (!fontPx || isNaN(fontPx)) break;
    if (fontPx <= MIN_FONT_PX) break;
    // Re-probe with the current font size.
    const probe2 = document.createElement("pre");
    probe2.style.cssText =
      "font-family: inherit; font-size: " + cs2.fontSize +
      "; visibility: hidden; position: absolute; white-space: pre; " +
      "margin: 0; padding: 0; pointer-events: none; z-index: -1;";
    probe2.appendChild(panel.cloneNode(true));
    document.body.appendChild(probe2);
    const w = probe2.scrollWidth;
    document.body.removeChild(probe2);
    if (w <= containerWidth) break;
    // Step down by 1px.  Box-drawing characters don't scale linearly
    // with font size on every font, so a 1px step is more reliable
    // than a proportional jump.
    $terminal.style.fontSize = (fontPx - 1) + "px";
    lastAppliedFontPx = fontPx - 1;
  }}
  // Tell the server the new (smaller) column count.
  reportWidth();
}}

// ---------------------------------------------------------------------------
// Output handling
// ---------------------------------------------------------------------------
function appendHtml(html) {{
  // Wrap in a span so we can find it later if needed; the inner
  // HTML already has the inline styles.
  const span = document.createElement("span");
  span.innerHTML = html;
  // The output <pre> is the first child; append spans inside it.
  $output.appendChild(span);
  scrollToBottom();
  // v6.0.1: shrink the terminal font if the new content is wider
  // than the viewport.  This keeps box-drawing panel borders and
  // tables aligned on portrait phones without triggering a
  // horizontal scrollbar.  Deferred via requestAnimationFrame so
  // the browser has actually laid out the new span before we
  // measure it.
  requestAnimationFrame(fitFontToViewport);
}}

function clearOutput() {{
  $output.innerHTML = "";
  // v6.0.1: clearing the output also resets the dynamic font size
  // so the next turn starts from the stylesheet default rather than
  // the shrunken size we may have applied to fit the previous turn.
  if (lastAppliedFontPx > 0) {{
    $terminal.style.fontSize = "";
    lastAppliedFontPx = 0;
  }}
}}

function scrollToBottom() {{
  $terminal.scrollTop = $terminal.scrollHeight;
}}

// ---------------------------------------------------------------------------
// Spinner
// ---------------------------------------------------------------------------
function fmtElapsed(sec) {{
  if (sec < 60) return Math.floor(sec) + "s";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m + "m " + s + "s";
}}

function spinnerTick() {{
  if (!spinnerActive) return;
  const now = (Date.now() - spinnerStartTime) / 1000;
  const frame = SPINNER_FRAMES[spinnerFrameIdx % SPINNER_FRAMES.length];
  const label = spinnerLabel || SPINNER_WORDS[spinnerWordIdx % SPINNER_WORDS.length];
  $spinner.textContent = "  " + frame + " " + label + "... (" + fmtElapsed(now) + ")   Ctrl+C to interrupt";
  spinnerFrameIdx++;
  if (spinnerFrameIdx % 16 === 0) spinnerWordIdx++;
  spinnerTimer = setTimeout(spinnerTick, 90);
}}

function spinnerStart(label) {{
  spinnerActive = true;
  spinnerLabel = label;
  spinnerFrameIdx = 0;
  spinnerWordIdx = 0;
  spinnerStartTime = Date.now();
  $spinner.style.display = "block";
  if (spinnerTimer) clearTimeout(spinnerTimer);
  spinnerTick();
  scrollToBottom();
}}

function spinnerStop() {{
  spinnerActive = false;
  if (spinnerTimer) {{ clearTimeout(spinnerTimer); spinnerTimer = null; }}
  $spinner.style.display = "none";
  $spinner.textContent = "";
}}

// ---------------------------------------------------------------------------
// Input handling
// ---------------------------------------------------------------------------
function setBusy(b) {{
  busy = b;
  $input.disabled = b;
  $send.disabled = b;
  // v7.0.0: show the Stop button only while the agent is busy.
  if (b) {{
    $stop.classList.add("visible");
  }} else {{
    $stop.classList.remove("visible");
  }}
  $statusState.textContent = b ? "working" : "idle";
  $statusState.style.color = b ? "#f9e2af" : "#a6e3a1";
  if (!b) $input.focus();
}}

function sendInput() {{
  const text = $input.value;
  if (!text.trim() && !text.startsWith("/")) return;
  if (busy) return;
  $input.value = "";
  hideAutocomplete();
  // Echo the user's input locally (the server also broadcasts it via
  // _render_user_message, but echoing here makes the UI feel instant).
  // We do NOT echo here -- the server's user-message echo will arrive
  // via SSE and we'd duplicate it.  Just send.
  fetch("/input", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ text: text }})
  }}).catch(err => {{
    appendHtml('<span style="color:#f38ba8">send failed: ' +
               escapeHtml(String(err)) + '</span>');
  }});
}}

function escapeHtml(s) {{
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

// ---------------------------------------------------------------------------
// Autocomplete (slash commands)
// ---------------------------------------------------------------------------
function showAutocomplete(prefix) {{
  if (!prefix.startsWith("/")) {{ hideAutocomplete(); return; }}
  const lower = prefix.toLowerCase();
  const matches = SLASH_COMMANDS.filter(c => c.cmd.toLowerCase().startsWith(lower));
  if (matches.length === 0) {{ hideAutocomplete(); return; }}
  acItems = matches;
  acSelected = 0;
  $autocomplete.innerHTML = matches.map((c, i) =>
    '<div class="ac-item' + (i === 0 ? ' selected' : '') + '" data-idx="' + i + '">' +
      '<span class="ac-cmd">' + escapeHtml(c.cmd) + '</span>' +
      '<span class="ac-desc">' + escapeHtml(c.desc) + '</span>' +
    '</div>'
  ).join("");
  // Position above the input row.
  const rect = $input.getBoundingClientRect();
  $autocomplete.style.display = "block";
  $autocomplete.style.left = rect.left + "px";
  $autocomplete.style.bottom = (window.innerHeight - rect.top + 4) + "px";
  $autocomplete.style.maxHeight = "180px";
  $autocomplete.querySelectorAll(".ac-item").forEach(el => {{
    el.addEventListener("click", () => {{
      const idx = parseInt(el.dataset.idx, 10);
      $input.value = acItems[idx].cmd + " ";
      hideAutocomplete();
      $input.focus();
    }});
  }});
}}

function hideAutocomplete() {{
  $autocomplete.style.display = "none";
  $autocomplete.innerHTML = "";
  acItems = [];
  acSelected = -1;
}}

function moveAcSelection(delta) {{
  if (acItems.length === 0) return;
  acSelected = (acSelected + delta + acItems.length) % acItems.length;
  $autocomplete.querySelectorAll(".ac-item").forEach((el, i) => {{
    el.classList.toggle("selected", i === acSelected);
  }});
}}

function applyAcSelection() {{
  if (acItems.length === 0 || acSelected < 0) return false;
  $input.value = acItems[acSelected].cmd + " ";
  hideAutocomplete();
  $input.focus();
  return true;
}}

// ---------------------------------------------------------------------------
// SSE event stream
// ---------------------------------------------------------------------------
function connectSSE() {{
  const es = new EventSource("/events");
  es.onmessage = (ev) => {{
    let data;
    try {{ data = JSON.parse(ev.data); }} catch (e) {{ return; }}
    handleEvent(data);
  }};
  es.onerror = () => {{
    // Browser auto-reconnects; just update status.
    $statusState.textContent = "reconnecting";
    $statusState.style.color = "#f38ba8";
  }};
}}

function handleEvent(ev) {{
  switch (ev.type) {{
    case "html":
      appendHtml(ev.html);
      break;
    case "clear":
      clearOutput();
      break;
    case "spinner_start":
      spinnerStart(ev.label || null);
      break;
    case "spinner_stop":
      spinnerStop();
      break;
    case "prompt_ready":
      setBusy(false);
      break;
    case "prompt_busy":
      setBusy(true);
      break;
    case "permission":
      showPermission(ev);
      break;
    case "permission_resolved":
      hidePermission();
      break;
    case "bye":
      setBusy(true);
      $input.disabled = true;
      $send.disabled = true;
      $byeBanner.classList.add("visible");
      $statusState.textContent = "ended";
      $statusState.style.color = "#f38ba8";
      break;
    case "clients":
      $statusClients.textContent = "clients: " + (ev.count || 0);
      if (ev.char_width) $statusWidth.textContent = "cols: " + ev.char_width;
      break;
    default:
      // Unknown event -- ignore.
      break;
  }}
}}

// ---------------------------------------------------------------------------
// Permission
// ---------------------------------------------------------------------------
let currentPermId = null;
function showPermission(ev) {{
  currentPermId = ev.id;
  $permTarget.textContent = ev.key + " : " + ev.target;
  $permission.classList.add("visible");
}}
function hidePermission() {{
  $permission.classList.remove("visible");
  currentPermId = null;
}}
$permButtons.forEach(btn => {{
  btn.addEventListener("click", () => {{
    if (!currentPermId) return;
    const choice = btn.dataset.choice;
    fetch("/permission", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ id: currentPermId, choice: choice }})
    }}).catch(() => {{}});
    hidePermission();
  }});
}});

// ---------------------------------------------------------------------------
// Wire up DOM events
// ---------------------------------------------------------------------------
$send.addEventListener("click", sendInput);

// v7.0.0: Stop button -- sends a POST /stop that calls the LLM
// client's interrupt().  The streaming loop polls the interrupt flag
// every 2s and raises KeyboardInterrupt, which the runtime catches
// and turns into a clean "interrupted" message.  The button is only
// visible while busy (see setBusy).
$stop.addEventListener("click", () => {{
  $stop.disabled = true;
  fetch("/stop", {{ method: "POST" }}).catch(() => {{}}).finally(() => {{
    $stop.disabled = false;
  }});
}});

$input.addEventListener("keydown", (ev) => {{
  if (acItems.length > 0) {{
    if (ev.key === "ArrowDown") {{ ev.preventDefault(); moveAcSelection(1); return; }}
    if (ev.key === "ArrowUp")   {{ ev.preventDefault(); moveAcSelection(-1); return; }}
    if (ev.key === "Tab")       {{ ev.preventDefault(); applyAcSelection(); return; }}
    if (ev.key === "Escape")    {{ hideAutocomplete(); return; }}
  }}
  if (ev.key === "Enter" && !ev.shiftKey) {{
    ev.preventDefault();
    if (acItems.length > 0 && acSelected >= 0) {{
      // If the user typed a complete command match, complete it; otherwise send.
      const typed = $input.value.trim().toLowerCase();
      const matched = acItems.find(c => c.cmd.toLowerCase() === typed);
      if (matched) {{ applyAcSelection(); return; }}
    }}
    sendInput();
  }}
}});

$input.addEventListener("input", (ev) => {{
  const val = $input.value;
  if (val.startsWith("/")) {{
    // Only show autocomplete if there's no space yet (we're still
    // completing the command name).
    if (val.indexOf(" ") === -1) showAutocomplete(val);
    else hideAutocomplete();
  }} else {{
    hideAutocomplete();
  }}
}});

// Re-detect char width on resize / orientation change.
let resizeTimer = null;
window.addEventListener("resize", () => {{
  if (resizeTimer) clearTimeout(resizeTimer);
  resizeTimer = setTimeout(reportWidth, 200);
}});
window.addEventListener("orientationchange", () => {{
  setTimeout(reportWidth, 300);
}});

// Clicking anywhere in the terminal focuses the input (so the user
// doesn't have to hunt for it on mobile).
$terminal.addEventListener("click", () => {{
  if (!$input.disabled) $input.focus();
}});

// ---------------------------------------------------------------------------
// v19.0.0: client-side console error capture + drag-and-drop file upload
// ---------------------------------------------------------------------------

// Capture uncaught JavaScript errors and unhandled promise rejections.
// These are POSTed to /client_error so the server can log them (and,
// in --browser mode, surface them to the agent's console_errors list).
window.addEventListener("error", (ev) => {{
  try {{
    const payload = {{
      type: "error",
      message: ev.message || String(ev),
      filename: ev.filename || "",
      lineno: ev.lineno || 0,
      colno: ev.colno || 0,
      stack: (ev.error && ev.error.stack) || "",
    }};
    fetch("/client_error", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify(payload),
    }}).catch(() => {{}});
  }} catch (e) {{}}
}});

window.addEventListener("unhandledrejection", (ev) => {{
  try {{
    const reason = ev.reason;
    const payload = {{
      type: "unhandledrejection",
      message: (reason && reason.message) || String(reason),
      stack: (reason && reason.stack) || "",
    }};
    fetch("/client_error", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify(payload),
    }}).catch(() => {{}});
  }} catch (e) {{}}
}});

// Drag-and-drop: when the user drags a file over the terminal area,
// highlight it; when they drop, read the file as text (for text files)
// or base64 (for binary files) and POST it to /upload.  The server
// saves it to the workspace and the agent can then read it.
// This is useful for attaching screenshots, CSVs, etc. without
// copy-pasting.
let dragCounter = 0;
const $term = document.getElementById("terminal");
if ($term) {{
  $term.addEventListener("dragenter", (ev) => {{
    ev.preventDefault();
    dragCounter++;
    $term.style.outline = "2px dashed #56B6C2";
    $term.style.outlineOffset = "-4px";
  }});
  $term.addEventListener("dragleave", (ev) => {{
    ev.preventDefault();
    dragCounter--;
    if (dragCounter <= 0) {{
      $term.style.outline = "";
      dragCounter = 0;
    }}
  }});
  $term.addEventListener("dragover", (ev) => {{
    ev.preventDefault();  // allow drop
  }});
  $term.addEventListener("drop", (ev) => {{
    ev.preventDefault();
    dragCounter = 0;
    $term.style.outline = "";
    const files = ev.dataTransfer && ev.dataTransfer.files;
    if (!files || files.length === 0) return;
    // Upload each dropped file.  We use FormData so the server can
    // handle both text and binary files uniformly.
    for (let i = 0; i < files.length; i++) {{
      const file = files[i];
      const formData = new FormData();
      formData.append("file", file, file.name);
      fetch("/upload", {{
        method: "POST",
        body: formData,
      }}).then((r) => r.json()).then((data) => {{
        if (data.error) {{
          const span = document.createElement("span");
          span.style.color = "#f38ba8";
          span.textContent = "upload failed: " + data.error;
          document.getElementById("output").appendChild(span);
        }} else {{
          const span = document.createElement("span");
          span.style.color = "#a6da95";
          span.textContent = "uploaded: " + (data.path || file.name);
          document.getElementById("output").appendChild(span);
        }}
      }}).catch((err) => {{
        const span = document.createElement("span");
        span.style.color = "#f38ba8";
        span.textContent = "upload failed: " + String(err);
        document.getElementById("output").appendChild(span);
      }});
    }}
  }});
}}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
window.addEventListener("DOMContentLoaded", () => {{
  $input.focus();
  // Initial width report (after layout settles).
  setTimeout(() => {{
    reportWidth();
    connectSSE();
  }}, 50);
}});
</script>
</body>
</html>
"""


__all__ = ["render_page"]
