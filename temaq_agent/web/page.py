"""Single-page HTML/CSS/JS for the web CUI (v19.2.0 full CLI layout).

Layout mirrors the terminal FixCUI: black terminal surface, the
rich-rendered welcome panel (streamed once from the server), a dim
rule + ``/help`` hint footer, a bold-cyan ``>`` prompt, the
``#303030`` user bar, and the same spinner glyphs/verbs.  New
server-sent panels (settings / sessions / files) are dim drawers on
the right edge so the terminal area itself stays CLI-faithful.

The page is self-contained (no external CSS/JS) and never scrolls
horizontally at page level.
"""
from __future__ import annotations

import json

from .. import __version__


def render_page(host: str, port: int, char_width: int = 100) -> str:
    """Return the full HTML document.  Values are substituted with
    ``str.replace`` on ``__TOKEN__`` markers (no ``str.format``), and
    the slash-command catalogue is injected from the single source of
    truth in :mod:`temaq_agent.cui_fix`."""
    try:
        from ..cui_fix import SLASH_COMMANDS
        slash = [{"cmd": k, "desc": v} for k, v in SLASH_COMMANDS.items()]
    except Exception:
        slash = []
    return (_TEMPLATE
            .replace("__VERSION__", str(__version__))
            .replace("__HOST__", str(host))
            .replace("__PORT__", str(port))
            .replace("__INITIAL_CHAR_WIDTH__", str(char_width))
            .replace("__SLASH_JSON__", json.dumps(slash, ensure_ascii=False)))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="theme-color" content="#000000">
<title>Tema_Q-Agent v__VERSION__</title>
<style>
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; height: 100%; width: 100%;
  overflow-x: hidden;
  background: #000000;
  color: #d0d0d0;
  font-family: "SFMono-Regular", "JetBrains Mono", "Cascadia Code",
               "Menlo", "Consolas", "Liberation Mono", "Noto Sans Mono CJK JP",
               monospace;
  -webkit-text-size-adjust: 100%;
  -webkit-font-smoothing: antialiased;
}
#app { display: flex; flex-direction: column; height: 100vh; height: 100dvh; width: 100%; }

/* ---------- terminal surface (CLI) ---------- */
#terminal {
  flex: 1 1 auto; overflow-y: auto; overflow-x: hidden;
  padding: 6px 10px 10px 10px;
  font-size: 14px; line-height: 1.42;
  word-break: break-word; -webkit-overflow-scrolling: touch;
}
#terminal pre { margin: 0; white-space: pre-wrap; word-break: break-word;
  overflow-wrap: anywhere; font-family: inherit; font-size: inherit; line-height: inherit; }
#terminal .panel-block, #terminal .table-block { overflow-x: auto; overflow-y: hidden; margin: 4px 0; }
#terminal .spinner-line { color: #56B6C2; font-weight: bold; padding: 2px 0 6px 0;
  white-space: pre-wrap; word-break: break-word; }
#terminal .user-msg { color: #ffffff; background: #303030; font-weight: bold;
  padding: 0 4px; white-space: pre-wrap; word-break: break-word; }

/* ---------- footer: rule + hint + prompt (CLI) ---------- */
#footer { flex: 0 0 auto; background: #000000; padding: 0 10px 8px 10px; }
#footer .rule { height: 1px; background: #555555; margin: 2px 0 4px 0; }
#footer .hint-row { display: flex; align-items: center; gap: 10px;
  font-size: 12px; color: #808080; margin-bottom: 4px; }
#footer .hint-row .spacer { flex: 1; }
#footer .hint-row button { background: none; border: none; color: #808080;
  font-family: inherit; font-size: 12px; cursor: pointer; padding: 2px 4px; }
#footer .hint-row button:hover { color: #56B6C2; }
#stats { color: #666666; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#input-row { display: flex; align-items: flex-start; gap: 6px; }
#input-row .prompt-glyph { color: #56B6C2; font-weight: bold; font-size: 15px;
  flex: 0 0 auto; padding-top: 5px; }
#input-field { flex: 1 1 auto; min-width: 0; background: #000000; border: none;
  color: #e6e6e6; font-family: inherit; font-size: 14px; line-height: 1.42;
  padding: 4px 2px; outline: none; resize: none; overflow-y: hidden; }
#input-field:disabled { color: #666666; }
#send-btn, #stop-btn { flex: 0 0 auto; background: none; font-family: inherit;
  font-size: 13px; padding: 5px 10px; cursor: pointer; margin-top: 2px; }
#send-btn { color: #56B6C2; border: 1px solid #444444; border-radius: 3px; }
#send-btn:disabled { color: #555555; border-color: #333333; cursor: not-allowed; }
#stop-btn { color: #ff8787; border: 1px solid #664444; border-radius: 3px; display: none; }
#stop-btn.visible { display: inline-block; }

/* ---------- permission banner (CLI yellow panel) ---------- */
#permission { display: none; flex: 0 0 auto; background: #000000;
  border: 1px solid #aaaa00; margin: 6px 10px; padding: 8px 10px; }
#permission.visible { display: block; }
#permission .perm-title { color: #ffff55; font-weight: bold; margin-bottom: 4px; font-size: 13px; }
#permission .perm-target { color: #e0e0e0; font-size: 12px; margin-bottom: 6px; word-break: break-all; }
#permission .perm-buttons { display: flex; flex-wrap: wrap; gap: 6px; }
#permission .perm-buttons button { flex: 1 1 auto; min-width: 90px; padding: 6px 10px;
  border: 1px solid #666666; background: #000000; color: #d0d0d0; border-radius: 3px;
  font-family: inherit; font-size: 12px; cursor: pointer; }
#permission .perm-buttons button.allow-all { border-color: #00aa00; color: #87e387; }
#permission .perm-buttons button.reject { border-color: #aa0000; color: #ff8787; }

/* ---------- question banner (CLI cyan panel) ---------- */
#question { display: none; flex: 0 0 auto; background: #000000;
  border: 1px solid #00aaaa; margin: 6px 10px; padding: 8px 10px; }
#question.visible { display: block; }
#question .q-title { color: #56B6C2; font-weight: bold; margin-bottom: 4px; font-size: 13px; }
#question .q-text { color: #e0e0e0; font-size: 13px; margin-bottom: 6px; white-space: pre-wrap; }
#question .q-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
#question .q-buttons button { padding: 6px 10px; border: 1px solid #00aaaa; background: #000;
  color: #d0d0d0; border-radius: 3px; font-family: inherit; font-size: 12px; cursor: pointer; }
#question .q-buttons button:hover { background: #303030; }
#question .q-row { display: flex; gap: 6px; }
#question .q-row input { flex: 1; min-width: 0; background: #000; border: 1px solid #444;
  color: #fff; font-family: inherit; font-size: 13px; padding: 6px 8px; }
#question .q-row button { color: #56B6C2; border: 1px solid #444; background: #000;
  font-family: inherit; padding: 6px 12px; cursor: pointer; }

/* ---------- autocomplete ---------- */
#autocomplete { display: none; position: absolute; background: #000000;
  border: 1px solid #666666; border-radius: 3px; max-height: 210px; overflow-y: auto;
  z-index: 30; font-size: 13px; min-width: 260px; }
#autocomplete .ac-item { padding: 4px 10px; cursor: pointer; color: #d0d0d0; white-space: nowrap; }
#autocomplete .ac-item .ac-cmd { color: #56B6C2; font-weight: bold; margin-right: 8px; }
#autocomplete .ac-item .ac-desc { color: #808080; }
#autocomplete .ac-item:hover, #autocomplete .ac-item.selected { background: #303030; }

/* ---------- drawers: settings / sessions / files ---------- */
.drawer { display: none; position: fixed; top: 0; right: 0; height: 100%;
  width: min(430px, 94vw); background: #0a0a0a; border-left: 1px solid #00aaaa;
  z-index: 50; overflow-y: auto; padding: 12px 14px 20px 14px; }
.drawer.open { display: block; }
.drawer h2 { color: #56B6C2; font-size: 14px; margin: 2px 0 10px 0; font-weight: bold; }
.drawer .close-btn { float: right; background: none; border: 1px solid #444; color: #999;
  font-family: inherit; cursor: pointer; padding: 2px 9px; border-radius: 3px; }
.drawer label { display: block; color: #999999; font-size: 12px; margin: 10px 0 3px 0; }
.drawer input[type=text], .drawer input[type=number], .drawer select {
  width: 100%; background: #000; border: 1px solid #444444; color: #eeeeee;
  font-family: inherit; font-size: 13px; padding: 6px 8px; }
.drawer input[type=checkbox] { width: 16px; height: 16px; accent-color: #00aaaa; }
.drawer .check-row { display: flex; align-items: center; gap: 8px; margin-top: 10px; }
.drawer .check-row label { margin: 0; color: #cccccc; font-size: 13px; }
.drawer .save-btn { margin-top: 16px; width: 100%; background: none; color: #56B6C2;
  border: 1px solid #00aaaa; font-family: inherit; font-size: 13px; padding: 8px; cursor: pointer; }
.drawer .note { color: #777777; font-size: 11px; margin-top: 8px; line-height: 1.5; }
.list-item { padding: 7px 8px; cursor: pointer; border-bottom: 1px solid #222222; }
.list-item:hover { background: #303030; }
.list-item .li-title { color: #e0e0e0; font-size: 12px; word-break: break-all; }
.list-item .li-sub { color: #777777; font-size: 11px; margin-top: 2px; }
#file-preview { margin-top: 10px; border-top: 1px solid #333; padding-top: 8px; }
#file-preview pre { white-space: pre-wrap; word-break: break-word; font-size: 12px;
  max-height: 45vh; overflow-y: auto; }
#file-preview img { max-width: 100%; }

#bye-banner { display: none; position: fixed; top: 50%; left: 50%;
  transform: translate(-50%, -50%); background: #000000; border: 1px solid #aa0000;
  border-radius: 4px; padding: 20px 30px; text-align: center; color: #ff8787;
  font-weight: bold; z-index: 100; }
#bye-banner.visible { display: block; }

@media (max-width: 720px) {
  #terminal { font-size: 12px; padding: 5px 8px 8px 8px; }
  #footer { padding: 0 8px 6px 8px; }
  #footer .hint-row { font-size: 11px; }
  #footer .hint-row #hint { white-space: nowrap; }
  #stats { display: none; }
  #input-field { font-size: 13px; }
}
#terminal::-webkit-scrollbar, #autocomplete::-webkit-scrollbar, .drawer::-webkit-scrollbar { width: 8px; height: 8px; }
#terminal::-webkit-scrollbar-track, #autocomplete::-webkit-scrollbar-track, .drawer::-webkit-scrollbar-track { background: #000; }
#terminal::-webkit-scrollbar-thumb, #autocomplete::-webkit-scrollbar-thumb, .drawer::-webkit-scrollbar-thumb { background: #444444; border-radius: 4px; }
</style>
</head>
<body>
<div id="app">
  <div id="terminal" tabindex="0">
    <pre id="output"></pre>
    <div id="spinner" class="spinner-line" style="display:none"></div>
  </div>

  <div id="question">
    <div class="q-title" id="q-title">? question</div>
    <div class="q-text" id="q-text"></div>
    <div class="q-buttons" id="q-buttons"></div>
    <div class="q-row">
      <input id="q-input" type="text" placeholder="answer..." autocomplete="off">
      <button id="q-send">Send</button>
    </div>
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
    <div class="rule"></div>
    <div class="hint-row">
      <span id="hint">/help for shortcuts</span>
      <span class="spacer"></span>
      <span id="stats"></span>
      <button id="btn-files" title="Workspace files">files</button>
      <button id="btn-sessions" title="Saved sessions">sessions</button>
      <button id="btn-settings" title="Settings">settings</button>
    </div>
    <div id="input-row">
      <span class="prompt-glyph">&gt;</span>
      <textarea id="input-field" rows="1" autocomplete="off" autocapitalize="off"
                autocorrect="off" spellcheck="false"
                placeholder="Type a message or /command... (Shift+Enter = newline)"></textarea>
      <button id="send-btn">Send</button>
      <button id="stop-btn">Stop</button>
    </div>
    <div id="autocomplete"></div>
  </div>
</div>

<div id="drawer-settings" class="drawer">
  <button class="close-btn" data-close="drawer-settings">x</button>
  <h2 data-i18n="settings_title">Settings</h2>
  <div id="settings-form"></div>
  <button class="save-btn" id="settings-save" data-i18n="save">Save settings</button>
  <div class="note" id="settings-note"></div>
</div>

<div id="drawer-sessions" class="drawer">
  <button class="close-btn" data-close="drawer-sessions">x</button>
  <h2 data-i18n="sessions_title">Sessions</h2>
  <div id="sessions-list"></div>
</div>

<div id="drawer-files" class="drawer">
  <button class="close-btn" data-close="drawer-files">x</button>
  <h2 data-i18n="files_title">Workspace files</h2>
  <input type="text" id="files-filter" placeholder="filter...">
  <div id="files-list"></div>
  <div id="file-preview"></div>
</div>

<div id="bye-banner">session ended</div>

<script>
"use strict";
const SLASH_COMMANDS = __SLASH_JSON__;
const SPINNER_FRAMES = ["\u00B7", "\u273B", "\u273D", "\u2736", "\u2722"];
const SPINNER_WORDS = ["Accomplishing","Actioning","Actualizing","Architecting","Baking","Beaming","Bootstrapping","Brewing","Calculating","Catalyzing","Cerebrating","Channeling","Churning","Cogitating","Composing","Computing","Concocting","Considering","Contemplating","Cooking","Crafting","Creating","Crunching","Crystallizing","Deciphering","Deliberating","Determining","Elucidating","Forging","Generating","Harmonizing","Hatching","Ideating","Imagining","Incubating","Inferring","Manifesting","Meandering","Mulling","Musing","Orchestrating","Pondering","Processing","Reasoning","Reflecting","Reticulating","Ruminating","Sketching","Synthesizing","Tempering","Thinking","Tinkering","Weaving","Working"];
const I18N = {
  ja: {settings_title:"\u8a2d\u5b9a", sessions_title:"\u30bb\u30c3\u30b7\u30e7\u30f3", files_title:"\u30ef\u30fc\u30af\u30b9\u30da\u30fc\u30b9\u30d5\u30a1\u30a4\u30eb", save:"\u8a2d\u5b9a\u3092\u4fdd\u5b58",
       hint:"/help \u3067\u30b3\u30de\u30f3\u30c9\u4e00\u89a7",
       note:"workspace / host / port / \u30e2\u30c7\u30ebURL / timeout / agent \u306f\u6b21\u56de\u8d77\u52d5\u6642\u306b\u53cd\u6620\u3055\u308c\u307e\u3059\u3002\u8a00\u8a9e\u30fbPDF\u30fb\u56de\u5305\u30fb\u30d5\u30c3\u30bf\u30fc\u30fb\u30b9\u30c6\u30c3\u30d7\u6570\u306f\u3059\u3050\u53cd\u6620\u3055\u308c\u307e\u3059\u3002"},
  en: {settings_title:"Settings", sessions_title:"Sessions", files_title:"Workspace files", save:"Save settings",
       hint:"/help for shortcuts",
       note:"workspace / host / port / model URL / timeout / agent apply on next launch. Language, PDF/images, footer and steps apply immediately."}
};
let lang = "auto";
const $ = (id) => document.getElementById(id);
const $output=$("output"), $terminal=$("terminal"), $spinner=$("spinner"),
  $input=$("input-field"), $send=$("send-btn"), $stop=$("stop-btn"),
  $permission=$("permission"), $permTarget=$("perm-target"),
  $stats=$("stats"), $hint=$("hint"), $byeBanner=$("bye-banner"),
  $autocomplete=$("autocomplete"), $question=$("question");
let busy=false, spinnerActive=false, spinnerLabel=null, spinnerTimer=null,
    spinnerFrameIdx=0, spinnerWordIdx=0, spinnerStartTime=0;
let acSelected=-1, acItems=[], currentPermId=null, currentQuestionId=null;
let historyArr=[]; try { historyArr = JSON.parse(localStorage.getItem("temaq-history")||"[]"); } catch(e) {}
let histIdx=-1;

const MIN_FONT_PX=8; let lastAppliedFontPx=0;
function _findWelcomePanelSpan(){
  for(const child of $output.children){
    const txt=child.textContent||"";
    for(let i=0;i<txt.length;i++){ const cp=txt.charCodeAt(i);
      if(cp>=0x2500&&cp<=0x257F) return child; }
  }
  return null;
}
function _probePanelWidth(panel){
  const probe=document.createElement("pre");
  probe.style.cssText="font-family: inherit; font-size: "+getComputedStyle($terminal).fontSize+
    "; visibility: hidden; position: absolute; white-space: pre; margin: 0; padding: 0; pointer-events: none; z-index: -1;";
  probe.appendChild(panel.cloneNode(true)); document.body.appendChild(probe);
  const w=probe.scrollWidth; document.body.removeChild(probe); return w;
}
function fitFontToViewport(){
  const panel=_findWelcomePanelSpan(); if(!panel) return;
  const containerWidth=$terminal.clientWidth;
  let fontPx=parseFloat(getComputedStyle($terminal).fontSize)||14;
  if(_probePanelWidth(panel)<=containerWidth){
    if(lastAppliedFontPx>0){ $terminal.style.fontSize=""; lastAppliedFontPx=0; reportWidth(); }
    return;
  }
  let safety=40;
  while(safety-->0 && fontPx>MIN_FONT_PX){
    fontPx-=1; $terminal.style.fontSize=fontPx+"px"; lastAppliedFontPx=fontPx;
    if(_probePanelWidth(panel)<=containerWidth) break;
  }
  reportWidth();
}
function escapeHtml(s){ return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
function scrollToBottom(){ $terminal.scrollTop=$terminal.scrollHeight; }
function appendHtml(html){
  const span=document.createElement("span"); span.innerHTML=html;
  $output.appendChild(span); scrollToBottom(); trimOutput();
  if(/[\u2500-\u257F]/.test(html)) requestAnimationFrame(fitFontToViewport);
}
function trimOutput(){ while ($output.children.length>400) $output.removeChild($output.firstChild); }
function clearOutput(){ $output.innerHTML="";
  if(lastAppliedFontPx>0){ $terminal.style.fontSize=""; lastAppliedFontPx=0; } }
function fmtElapsed(sec){ if(sec<60) return Math.floor(sec)+"s"; return Math.floor(sec/60)+"m "+Math.floor(sec%60)+"s"; }
function spinnerTick(){
  if(!spinnerActive) return;
  const now=(Date.now()-spinnerStartTime)/1000;
  const frame=SPINNER_FRAMES[spinnerFrameIdx%SPINNER_FRAMES.length];
  const label=spinnerLabel||SPINNER_WORDS[spinnerWordIdx%SPINNER_WORDS.length];
  $spinner.textContent="  "+frame+" "+label+"... ("+fmtElapsed(now)+")   Ctrl+C to interrupt";
  spinnerFrameIdx++; if(spinnerFrameIdx%16===0) spinnerWordIdx++;
  spinnerTimer=setTimeout(spinnerTick,90);
}
function spinnerStart(label){ spinnerActive=true; spinnerLabel=label; spinnerFrameIdx=0; spinnerWordIdx=0;
  spinnerStartTime=Date.now(); $spinner.style.display="block";
  if(spinnerTimer) clearTimeout(spinnerTimer); spinnerTick(); scrollToBottom(); }
function spinnerStop(){ spinnerActive=false;
  if(spinnerTimer){clearTimeout(spinnerTimer);spinnerTimer=null;}
  $spinner.style.display="none"; $spinner.textContent=""; }
function setBusy(b){ busy=b; $input.disabled=b; $send.disabled=b;
  $stop.classList.toggle("visible", b);
  if(!b){ $input.focus(); } }
function autoGrow(){ $input.style.height="auto";
  $input.style.height=Math.min($input.scrollHeight, window.innerHeight*0.35)+"px"; }
function pushHistory(t){ if(t && t!==historyArr[historyArr.length-1]) historyArr.push(t);
  if(historyArr.length>200) historyArr=historyArr.slice(-200);
  try{ localStorage.setItem("temaq-history", JSON.stringify(historyArr)); }catch(e){} histIdx=-1; }
function sendInput(){
  const text=$input.value;
  if(!text.trim()) return;
  if(busy) return;
  $input.value=""; autoGrow(); hideAutocomplete(); pushHistory(text);
  fetch("/input",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({text:text})}).catch(err=>{
    appendHtml('<span style="color:#ff8787">send failed: '+escapeHtml(String(err))+'</span>'); });
}
/* autocomplete */
function showAutocomplete(prefix){
  if(!prefix.startsWith("/")){ hideAutocomplete(); return; }
  const lower=prefix.toLowerCase();
  const matches=SLASH_COMMANDS.filter(c=>c.cmd.toLowerCase().startsWith(lower));
  if(!matches.length){ hideAutocomplete(); return; }
  acItems=matches; acSelected=0;
  $autocomplete.innerHTML=matches.map((c,i)=>
    '<div class="ac-item'+(i===0?' selected':'')+'" data-idx="'+i+'">'+
    '<span class="ac-cmd">'+escapeHtml(c.cmd)+'</span>'+
    '<span class="ac-desc">'+escapeHtml(c.desc)+'</span></div>').join("");
  const rect=$input.getBoundingClientRect();
  $autocomplete.style.display="block"; $autocomplete.style.left=rect.left+"px";
  $autocomplete.style.bottom=(window.innerHeight-rect.top+4)+"px";
  $autocomplete.querySelectorAll(".ac-item").forEach(el=>{
    el.addEventListener("click",()=>{ const idx=parseInt(el.dataset.idx,10);
      $input.value=acItems[idx].cmd+" "; hideAutocomplete(); $input.focus(); autoGrow(); }); });
}
function hideAutocomplete(){ $autocomplete.style.display="none"; $autocomplete.innerHTML=""; acItems=[]; acSelected=-1; }
function moveAcSelection(delta){ if(!acItems.length) return;
  acSelected=(acSelected+delta+acItems.length)%acItems.length;
  $autocomplete.querySelectorAll(".ac-item").forEach((el,i)=>el.classList.toggle("selected",i===acSelected)); }
function applyAcSelection(){ if(!acItems.length||acSelected<0) return false;
  $input.value=acItems[acSelected].cmd+" "; hideAutocomplete(); $input.focus(); autoGrow(); return true; }
/* permission */
function showPermission(ev){ currentPermId=ev.id; $permTarget.textContent=ev.key+" : "+ev.target;
  $permission.classList.add("visible"); }
function hidePermission(){ $permission.classList.remove("visible"); currentPermId=null; }
document.querySelectorAll("#permission .perm-buttons button").forEach(btn=>{
  btn.addEventListener("click",()=>{ if(!currentPermId) return;
    fetch("/permission",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({id:currentPermId,choice:btn.dataset.choice})}).catch(()=>{});
    hidePermission(); }); });
/* question */
function showQuestion(ev){ currentQuestionId=ev.id;
  $("q-title").textContent="? "+(ev.header||"question");
  $("q-text").textContent=ev.text||"";
  const box=$("q-buttons"); box.innerHTML="";
  (ev.options||[]).forEach(opt=>{ const b=document.createElement("button"); b.textContent=opt;
    b.addEventListener("click",()=>answerQuestion(opt)); box.appendChild(b); });
  $question.classList.add("visible"); }
function hideQuestion(){ $question.classList.remove("visible"); currentQuestionId=null; }
function answerQuestion(ans){ if(!currentQuestionId) return;
  fetch("/question",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({id:currentQuestionId,answer:ans})}).catch(()=>{});
  hideQuestion(); }
$("q-send").addEventListener("click",()=>answerQuestion($("q-input").value));
$("q-input").addEventListener("keydown",ev=>{ if(ev.key==="Enter") answerQuestion(ev.target.value); });
/* width report */
function getCharWidth(){
  const test=document.createElement("span");
  test.style.cssText="font-family: inherit; font-size: "+getComputedStyle($terminal).fontSize+"; visibility: hidden; position: absolute; white-space: pre;";
  test.textContent="M".repeat(100); document.body.appendChild(test);
  const w100=test.getBoundingClientRect().width; document.body.removeChild(test);
  if(!w100) return 80;
  let cols=Math.floor(($terminal.clientWidth-24)/(w100/100));
  return Math.max(30, Math.min(220, cols));
}
function reportWidth(){ const w=getCharWidth();
  fetch("/resize",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({width:w})}).catch(()=>{}); }
/* state poll: model / cost / language */
function pollState(){
  fetch("/state").then(r=>r.json()).then(s=>{
    const st=s.stats||{};
    $stats.textContent=(s.model||"")+" \u00b7 in ~"+(st.tokens_in||0)+" \u00b7 out ~"+(st.tokens_out||0)+" \u00b7 tools "+(st.tool_calls||0);
    if(s.language && s.language!==lang){ lang=s.language; applyI18n(); }
  }).catch(()=>{});
}
function applyI18n(){
  const d=I18N[lang==="ja"?"ja":"en"];
  document.querySelectorAll("[data-i18n]").forEach(el=>{ const k=el.dataset.i18n; if(d[k]) el.textContent=d[k]; });
  $hint.textContent=d.hint; $("settings-note").textContent=d.note;
}
/* drawers */
function openDrawer(id){ document.querySelectorAll(".drawer").forEach(d=>d.classList.remove("open"));
  $(id).classList.add("open"); }
function closeDrawers(){ document.querySelectorAll(".drawer").forEach(d=>d.classList.remove("open")); }
document.querySelectorAll("[data-close]").forEach(b=>b.addEventListener("click",closeDrawers));
$("btn-settings").addEventListener("click",()=>{ loadSettings(); openDrawer("drawer-settings"); });
$("btn-sessions").addEventListener("click",()=>{ loadSessions(); openDrawer("drawer-sessions"); });
$("btn-files").addEventListener("click",()=>{ loadFiles(""); openDrawer("drawer-files"); });
/* settings form */
const SETTING_FIELDS=[
  {key:"language", label:"language (auto/ja/en)", type:"select", options:["auto","ja","en"]},
  {key:"enable_pdf_input", label:"enable_pdf_input", type:"checkbox"},
  {key:"enable_image_input", label:"enable_image_input (vision models)", type:"checkbox"},
  {key:"allow_sensitive_workspace", label:"allow_sensitive_workspace", type:"checkbox"},
  {key:"show_token_footer", label:"show_token_footer", type:"checkbox"},
  {key:"auto", label:"auto (auto-approve)", type:"checkbox"},
  {key:"max_steps", label:"max_steps", type:"number"},
  {key:"context_budget", label:"context_budget", type:"number"},
  {key:"agent", label:"agent (next launch)", type:"select", options:["build","plan"]},
  {key:"workspace", label:"workspace (next launch)", type:"text"},
  {key:"llm_url", label:"llm.url (next launch)", type:"text"},
  {key:"llm_model", label:"llm.model", type:"text"},
  {key:"llm_timeout", label:"llm.timeout (next launch)", type:"number"},
  {key:"host", label:"host (next launch)", type:"text"},
  {key:"port", label:"port (next launch)", type:"number"}];
let settingsData=null;
function loadSettings(){
  fetch("/settings").then(r=>r.json()).then(s=>{
    settingsData=s; if(s.language) lang=s.language; applyI18n();
    const form=$("settings-form"); form.innerHTML="";
    SETTING_FIELDS.forEach(f=>{
      const wrap=document.createElement("div");
      const val=s[f.key];
      if(f.type==="checkbox"){
        wrap.className="check-row";
        wrap.innerHTML='<input type="checkbox" id="set_'+f.key+'"'+(val?" checked":"")+'><label for="set_'+f.key+'">'+escapeHtml(f.label)+'</label>';
      } else if(f.type==="select"){
        wrap.innerHTML='<label>'+escapeHtml(f.label)+'</label><select id="set_'+f.key+'">'+
          f.options.map(o=>'<option'+(o===String(val)?" selected":"")+'>'+escapeHtml(o)+'</option>').join("")+'</select>';
      } else {
        wrap.innerHTML='<label>'+escapeHtml(f.label)+'</label><input type="'+f.type+'" id="set_'+f.key+'" value="'+escapeHtml(val==null?"":val)+'">';
      }
      form.appendChild(wrap);
    });
    const note=$("settings-note");
    note.textContent=$("settings-note").textContent+
      " config: "+(s.config_file||"")+" api_key: "+(s.llm_api_key_set?"set (hidden)":"not set");
  }).catch(()=>{});
}
$("settings-save").addEventListener("click",()=>{
  if(!settingsData) return;
  const updates={};
  SETTING_FIELDS.forEach(f=>{
    const el=$("set_"+f.key); if(!el) return;
    if(f.type==="checkbox") updates[f.key]=el.checked;
    else if(f.type==="number") updates[f.key]=el.value===""?null:Number(el.value);
    else updates[f.key]=el.value;
  });
  // map display keys back to config keys
  const mapped={};
  Object.keys(updates).forEach(k=>{
    if(updates[k]===null||updates[k]===undefined) return;
    if(k==="llm_url") mapped["llm.url"]=updates[k];
    else if(k==="llm_model") mapped["llm.model"]=updates[k];
    else if(k==="llm_timeout") mapped["llm.timeout"]=updates[k];
    else mapped[k]=updates[k];
  });
  fetch("/settings",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({updates:mapped})}).then(r=>r.json()).then(res=>{
      if(res.error){ alert(res.error); return; }
      settingsData=res.settings; if(res.settings.language) lang=res.settings.language;
      applyI18n(); pollState();
      const rst=(res.restart_required||[]).join(", ");
      appendHtml('<span style="color:#56B6C2">settings saved'+(rst?(" (restart for: "+escapeHtml(rst)+")"):"")+'</span><br>');
    }).catch(()=>{});
});
/* sessions drawer */
function loadSessions(){
  fetch("/sessions").then(r=>r.json()).then(d=>{
    const box=$("sessions-list"); box.innerHTML="";
    (d.sessions||[]).forEach(row=>{
      const div=document.createElement("div"); div.className="list-item";
      div.innerHTML='<div class="li-title">'+escapeHtml(row.id)+(row.id===d.current?" (current)":"")+'</div>'+
        '<div class="li-sub">'+escapeHtml(row.agent||"")+' \u00b7 '+escapeHtml(String(row.messages||0))+' msgs \u00b7 '+escapeHtml(row.preview||"")+'</div>';
      div.addEventListener("click",()=>{
        fetch("/resume",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({id:row.id})}).then(()=>closeDrawers()); });
      box.appendChild(div);
    });
    if(!(d.sessions||[]).length) box.innerHTML='<div class="li-sub">no saved sessions</div>';
  }).catch(()=>{});
}
/* files drawer */
function loadFiles(filter){
  fetch("/files").then(r=>r.json()).then(d=>{
    const box=$("files-list"); box.innerHTML="";
    const files=(d.files||[]).filter(f=>!filter||f.toLowerCase().includes(filter.toLowerCase()));
    files.slice(0,300).forEach(f=>{
      const div=document.createElement("div"); div.className="list-item";
      div.innerHTML='<div class="li-title">'+escapeHtml(f)+'</div>';
      div.addEventListener("click",()=>previewFile(f));
      box.appendChild(div);
    });
    if(!files.length) box.innerHTML='<div class="li-sub">no files</div>';
  }).catch(()=>{});
}
function previewFile(path){
  const prev=$("file-preview"); prev.innerHTML='<div class="li-sub">'+escapeHtml(path)+'</div>';
  const isImg=/\.(png|jpe?g|gif|webp|bmp)$/i.test(path);
  if(isImg){
    const img=document.createElement("img"); img.src="/file?path="+encodeURIComponent(path);
    prev.appendChild(img); return;
  }
  fetch("/file?path="+encodeURIComponent(path)).then(r=>r.json()).then(d=>{
    const pre=document.createElement("pre"); pre.textContent=d.error||d.content||"";
    prev.appendChild(pre);
  }).catch(()=>{});
}
$("files-filter").addEventListener("input",ev=>loadFiles(ev.target.value));
/* SSE */
function connectSSE(){
  const es=new EventSource("/events");
  es.onmessage=(ev)=>{ let data; try{ data=JSON.parse(ev.data); }catch(e){ return; } handleEvent(data); };
  es.onerror=()=>{ $stats.textContent="reconnecting..."; };
}
function handleEvent(ev){
  switch(ev.type){
    case "html": appendHtml(ev.html); break;
    case "clear": clearOutput(); break;
    case "spinner_start": spinnerStart(ev.label||null); break;
    case "spinner_stop": spinnerStop(); break;
    case "prompt_ready": setBusy(false); break;
    case "prompt_busy": setBusy(true); break;
    case "permission": showPermission(ev); break;
    case "permission_resolved": hidePermission(); break;
    case "question": showQuestion(ev); break;
    case "question_resolved": hideQuestion(); break;
    case "subagent":
      appendHtml('<span style="color:#808080">'+escapeHtml(ev.text||"")+'</span><br>'); break;
    case "settings_changed": if($("drawer-settings").classList.contains("open")) loadSettings(); pollState(); break;
    case "stats": pollState(); break;
    case "bye":
      $input.disabled=true; $send.disabled=true; $byeBanner.classList.add("visible"); break;
    case "clients": break;
    default: break;
  }
}
/* input wiring */
$send.addEventListener("click",sendInput);
$stop.addEventListener("click",()=>{
  $stop.disabled=true;
  fetch("/stop",{method:"POST"}).catch(()=>{}).finally(()=>{ $stop.disabled=false; });
});
$input.addEventListener("keydown",(ev)=>{
  if(ev.ctrlKey && ev.key.toLowerCase()==="c" && busy){
    fetch("/stop",{method:"POST"}).catch(()=>{}); return;
  }
  if(acItems.length>0){
    if(ev.key==="ArrowDown"){ ev.preventDefault(); moveAcSelection(1); return; }
    if(ev.key==="ArrowUp"){ ev.preventDefault(); moveAcSelection(-1); return; }
    if(ev.key==="Tab"){ ev.preventDefault(); applyAcSelection(); return; }
    if(ev.key==="Escape"){ hideAutocomplete(); return; }
  }
  if(ev.key==="ArrowUp" && !$input.value.includes("\n")){
    if(histIdx<0) histIdx=historyArr.length;
    if(histIdx>0){ histIdx--; $input.value=historyArr[histIdx]||""; autoGrow(); ev.preventDefault(); }
    return;
  }
  if(ev.key==="ArrowDown" && !$input.value.includes("\n") && histIdx>=0){
    histIdx++;
    $input.value=histIdx<historyArr.length?historyArr[histIdx]:"";
    if(histIdx>=historyArr.length) histIdx=-1;
    autoGrow(); ev.preventDefault(); return;
  }
  if(ev.key==="Enter" && !ev.shiftKey){
    ev.preventDefault();
    if(acItems.length>0 && acSelected>=0){
      const typed=$input.value.trim().toLowerCase();
      if(acItems.find(c=>c.cmd.toLowerCase()===typed)){ applyAcSelection(); return; }
    }
    sendInput();
  }
});
$input.addEventListener("input",()=>{
  autoGrow();
  const val=$input.value;
  if(val.startsWith("/") && val.indexOf(" ")===-1 && val.indexOf("\n")===-1) showAutocomplete(val);
  else hideAutocomplete();
});
let resizeTimer=null;
window.addEventListener("resize",()=>{ if(resizeTimer) clearTimeout(resizeTimer);
  resizeTimer=setTimeout(()=>{ reportWidth(); autoGrow(); },200); });
window.addEventListener("orientationchange",()=>setTimeout(reportWidth,300));
$terminal.addEventListener("click",()=>{ if(!$input.disabled) $input.focus(); });
document.addEventListener("keydown",ev=>{ if(ev.key==="Escape") closeDrawers(); });
/* drag & drop upload */
let dragCounter=0;
$terminal.addEventListener("dragenter",ev=>{ ev.preventDefault(); dragCounter++;
  $terminal.style.outline="2px dashed #56B6C2"; $terminal.style.outlineOffset="-4px"; });
$terminal.addEventListener("dragleave",ev=>{ dragCounter--;
  if(dragCounter<=0){ $terminal.style.outline=""; dragCounter=0; } });
$terminal.addEventListener("dragover",ev=>ev.preventDefault());
$terminal.addEventListener("drop",ev=>{
  ev.preventDefault(); dragCounter=0; $terminal.style.outline="";
  const files=ev.dataTransfer&&ev.dataTransfer.files;
  if(!files||!files.length) return;
  for(let i=0;i<files.length;i++){
    const file=files[i]; const fd=new FormData(); fd.append("file",file,file.name);
    fetch("/upload",{method:"POST",body:fd}).then(r=>r.json()).then(data=>{
      if(data.error) appendHtml('<span style="color:#ff8787">upload failed: '+escapeHtml(data.error)+'</span><br>');
      else appendHtml('<span style="color:#87e387">uploaded: '+escapeHtml(data.path||file.name)+'</span><br>');
    }).catch(err=>appendHtml('<span style="color:#ff8787">upload failed: '+escapeHtml(String(err))+'</span><br>'));
  }
});
/* client error capture */
window.addEventListener("error",ev=>{
  try{ fetch("/client_error",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({type:"error",message:ev.message||String(ev),filename:ev.filename||"",lineno:ev.lineno||0,colno:ev.colno||0,stack:(ev.error&&ev.error.stack)||""})}).catch(()=>{}); }catch(e){}
});
window.addEventListener("unhandledrejection",ev=>{
  try{ const r=ev.reason; fetch("/client_error",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({type:"unhandledrejection",message:(r&&r.message)||String(r),stack:(r&&r.stack)||""})}).catch(()=>{}); }catch(e){}
});
window.addEventListener("DOMContentLoaded",()=>{
  fetch("/skills").then(r=>r.json()).then(d=>{
    (d.skills||[]).forEach(s=>{
      if(!SLASH_COMMANDS.some(c=>c.cmd===s.cmd)) SLASH_COMMANDS.push(s);
    });
  }).catch(()=>{});
  if(window.innerWidth<720) $input.placeholder="Type a message or /command...";
  $input.focus(); autoGrow();
  setTimeout(()=>{ reportWidth(); connectSSE(); pollState(); setInterval(pollState,3000); },50);
});
</script>
</body>
</html>
"""


__all__ = ["render_page"]
