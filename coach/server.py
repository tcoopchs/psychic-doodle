#!/usr/bin/env python3
"""Zero-dependency stateless web server (and optional CLI) for the Guided Reading Coach.

Run:
    python3 -m coach.server                  # starts web UI on http://127.0.0.1:8000
    python3 -m coach.server --port 8080      # custom port
    python3 -m coach.server --cli            # run interactively in the terminal

Optional live LLM coaching/grading (auto-detected if an API key env var is set):
    XAI_KEY=... python3 -m coach.server
    XAI_API_KEY=... python3 -m coach.server
    GEMINI_API_KEY=... python3 -m coach.server
    OPENAI_API_KEY=... python3 -m coach.server
    DEEPSEEK_API_KEY=... python3 -m coach.server
    ANTHROPIC_API_KEY=... python3 -m coach.server
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from coach.engine import LessonEngine, TokenSigner
from coach.grader import SemanticGrader, load_dotenv
from coach.progression import DEFAULT_CARRY

DEFAULT_LESSON = REPO_ROOT / "lessons" / "argument_evidence_band_10_1_demo.json"

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Guided Reading Coach — v2</title>
<style>
  :root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --ink: #18202c;
    --muted: #5a6577;
    --border: #dfe4ec;
    --accent: #1d4ed8;
    --accent-soft: #eff6ff;
    --ok: #15803d;
    --ok-soft: #f0fdf4;
    --ok-border: #bbf7d0;
    --coach: #4338ca;
    --coach-soft: #eef2ff;
    --coach-border: #c7d2fe;
    --miss: #9a3412;
    --miss-soft: #fff7ed;
    --miss-border: #fed7aa;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --code-bg: #0f172a;
    --code-ink: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 14px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }
  .title-block h1 { margin: 0; font-size: 1.05rem; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .title-block .sub { font-size: 0.85rem; color: var(--muted); margin-top: 2px; }
  .skill-chip {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--coach-soft);
    color: var(--coach);
    border: 1px solid var(--coach-border);
  }
  .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .pill {
    font-size: 0.78rem;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--muted);
    font-weight: 600;
  }
  button {
    font: inherit;
    cursor: pointer;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--ink);
    padding: 7px 13px;
    font-size: 0.87rem;
    font-weight: 500;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover:not(:disabled) { background: #f8fafc; border-color: #cbd5e1; }
  button.primary {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  button.primary:hover:not(:disabled) { background: #1e40af; border-color: #1e40af; }
  button.link-btn {
    background: var(--coach-soft);
    border-color: var(--coach-border);
    color: var(--coach);
  }
  button.link-btn:hover:not(:disabled) { background: #e0e7ff; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }

  /* Optional collapsible Skill Guide drawer */
  .guide-drawer {
    max-width: 1240px;
    margin: 14px auto 0;
    padding: 0 16px;
    display: none;
  }
  .guide-drawer.open { display: block; }
  .guide-card {
    background: #fff;
    border: 1px solid var(--coach-border);
    border-left: 4px solid var(--coach);
    border-radius: 12px;
    padding: 16px 20px;
  }
  .guide-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .guide-head h2 { margin: 0; font-size: 0.98rem; color: var(--coach); }
  .guide-summary { margin: 0 0 10px; font-size: 0.92rem; color: var(--ink); }
  .guide-checks { margin: 0 0 12px; padding-left: 18px; font-size: 0.89rem; color: var(--ink); }
  .guide-checks li { margin-bottom: 4px; }
  .guide-example {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 0.87rem;
  }
  .guide-example strong { color: var(--coach); }

  main {
    max-width: 1360px;
    margin: 16px auto;
    padding: 0 16px 32px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 225px 340px;
    gap: 16px;
    align-items: start;
  }
  main.hide-inspector { grid-template-columns: minmax(0, 760px) 225px; justify-content: center; }
  main.hide-inspector #inspectorPanel { display: none; }
  @media (max-width: 1120px) {
    main { grid-template-columns: minmax(0, 1fr) 225px; }
    #inspectorPanel { grid-column: 1 / -1; }
  }
  @media (max-width: 760px) {
    main, main.hide-inspector { grid-template-columns: 1fr; }
    #railPanel { order: -1; }
    .rail-list { flex-direction: row; flex-wrap: wrap; }
    .rail-item { flex: 1 1 135px; }
  }
  .rail-head {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    font-size: 0.88rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .rail-count {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--muted);
  }
  .rail-list {
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .rail-item {
    width: 100%;
    text-align: left;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 11px;
    border-radius: 9px;
    border: 1px solid var(--border);
    background: #fcfcfd;
    transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
  }
  button.rail-item.rail-link {
    cursor: pointer;
  }
  button.rail-item.rail-link:hover {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.12);
  }
  button.rail-item.rail-link:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  .rail-item.status-upcoming {
    cursor: default;
    opacity: 0.78;
  }
  @keyframes questionFlash {
    0% { box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.35); }
    100% { box-shadow: 0 0 0 0 rgba(29, 78, 216, 0); }
  }
  .question-box.flash-focus {
    animation: questionFlash 0.9s ease-out;
  }
  .rail-item.current {
    border-color: #93c5fd;
    background: var(--accent-soft);
  }
  .rail-item.status-attempt_2 {
    border-color: var(--coach-border);
    background: var(--coach-soft);
  }
  .rail-item.status-weigh_in {
    border-color: #fde68a;
    background: var(--warn-soft);
  }
  .rail-item.status-unaided {
    border-color: var(--ok-border);
    background: var(--ok-soft);
  }
  .rail-item.status-guided {
    border-color: #99f6e4;
    background: #f0fdfa;
  }
  .rail-item.status-miss_caught {
    border-color: #cbd5e1;
    background: #f8fafc;
  }
  .rail-item.status-miss {
    border-color: var(--miss-border);
    background: var(--miss-soft);
  }
  .rail-text {
    display: flex;
    flex-direction: column;
    min-width: 0;
  }
  .rail-label {
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.25;
  }
  .rail-item.status-upcoming .rail-label {
    color: var(--muted);
    font-weight: 500;
  }
  .rail-note {
    font-size: 0.73rem;
    color: var(--muted);
    margin-top: 2px;
    line-height: 1.2;
  }
  .rail-face {
    flex-shrink: 0;
    width: 30px;
    height: 30px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .chat-feed {
    padding: 20px;
    min-height: 450px;
    max-height: 68vh;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  /* Upfront briefing card */
  .briefing-card {
    background: #fcfdff;
    border: 1px solid var(--coach-border);
    border-radius: 10px;
    padding: 18px;
  }
  .briefing-kicker {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
    color: var(--coach);
    margin-bottom: 6px;
  }
  .briefing-goal {
    font-size: 1rem;
    font-weight: 600;
    margin: 0 0 8px;
  }
  .briefing-note {
    font-size: 0.88rem;
    color: var(--muted);
    margin: 0 0 14px;
  }
  .briefing-actions { display: flex; gap: 10px; flex-wrap: wrap; }

  .msg {
    max-width: 92%;
    padding: 11px 14px;
    border-radius: 10px;
    font-size: 0.94rem;
    white-space: pre-wrap;
  }
  .msg.tutor {
    align-self: flex-start;
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
  }
  .msg.ok {
    align-self: flex-start;
    background: var(--ok-soft);
    border: 1px solid var(--ok-border);
    color: #14532d;
  }
  .msg.coach {
    align-self: flex-start;
    background: var(--coach-soft);
    border: 1px solid var(--coach-border);
    color: #1e1b4b;
  }
  .msg.miss {
    align-self: flex-start;
    background: var(--miss-soft);
    border: 1px solid var(--miss-border);
    color: #7c2d12;
  }
  .msg.yellow_card {
    align-self: flex-start;
    background: #fefce8;
    border: 1px solid #facc15;
    border-left: 5px solid #eab308;
    color: #713f12;
  }
  .msg.aside {
    align-self: flex-start;
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    border-left: 5px solid #0f766e;
    color: #134e4a;
  }
  .msg.redirect {
    align-self: flex-start;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #64748b;
    color: #334155;
  }
  .aside-head {
    font-size: 0.72rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #0f766e;
    margin-bottom: 5px;
  }
  .msg.redirect .aside-head {
    color: #475569;
  }
  .reanchor-callout {
    margin-top: 9px;
    padding: 7px 10px;
    background: rgba(255, 255, 255, 0.85);
    border-top: 1px dashed #94a3b8;
    border-radius: 5px;
    font-size: 0.85rem;
    color: #1e293b;
  }
  .reanchor-label {
    font-size: 0.69rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 2px;
  }
  .yellow-card-head {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 0.74rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #854d0e;
    margin-bottom: 5px;
  }
  .yellow-card-icon {
    display: inline-block;
    width: 11px;
    height: 15px;
    border-radius: 2px;
    background: #facc15;
    border: 1px solid #ca8a04;
    box-shadow: 0 1px 1px rgba(0, 0, 0, 0.12);
  }
  .msg.meta {
    align-self: flex-start;
    background: transparent;
    color: var(--muted);
    font-size: 0.82rem;
    padding: 2px 4px;
  }
  .msg.student {
    align-self: flex-end;
    background: var(--accent);
    color: #fff;
  }
  .clue-callout {
    margin-top: 9px;
    padding: 8px 11px;
    background: rgba(255, 255, 255, 0.82);
    border-left: 3px solid var(--coach);
    border-radius: 6px;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 0.9rem;
    color: var(--ink);
  }
  .clue-label {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 700;
    color: var(--coach);
    margin-bottom: 3px;
  }

  .passage-box {
    background: #fcfcfd;
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 8px;
    padding: 14px 16px;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1rem;
    line-height: 1.65;
    white-space: pre-wrap;
  }
  .passage-label {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    font-weight: 700;
    margin-bottom: 6px;
  }
  .question-box {
    background: var(--accent-soft);
    border: 1px solid #bfdbfe;
    border-radius: 8px;
    padding: 13px 15px;
  }
  .question-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 5px;
  }
  .question-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    font-weight: 700;
  }
  .question-prompt { font-weight: 600; font-size: 0.97rem; white-space: pre-wrap; }
  .watch-for {
    margin-top: 9px;
    padding: 7px 10px;
    background: rgba(255, 255, 255, 0.72);
    border-left: 3px solid #60a5fa;
    border-radius: 6px;
    font-size: 0.85rem;
    color: #334155;
  }
  .watch-for strong { color: #1e40af; }

  /* Two-choice weigh-in cards */
  .choice-box {
    background: #fff;
    border: 1px solid var(--miss-border);
    border-radius: 10px;
    padding: 13px 15px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .choice-prompt { font-size: 0.9rem; font-weight: 600; color: var(--ink); }
  .choice-btn {
    text-align: left;
    display: flex;
    gap: 10px;
    align-items: flex-start;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
    background: #f8fafc;
    font-size: 0.91rem;
    line-height: 1.45;
  }
  .choice-btn:hover:not(:disabled) {
    background: var(--accent-soft);
    border-color: var(--accent);
  }
  .choice-key {
    flex-shrink: 0;
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background: var(--accent);
    color: #fff;
    font-weight: 700;
    font-size: 0.82rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  /* Summary & ticket */
  .summary-box {
    background: #fff;
    border: 1px solid var(--ok-border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .summary-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin: 10px 0 12px;
  }
  .stat-tile {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    text-align: center;
  }
  .stat-num { font-size: 1.2rem; font-weight: 700; color: var(--ink); }
  .stat-lbl { font-size: 0.74rem; color: var(--muted); }
  .ticket-row {
    display: flex;
    gap: 8px;
    align-items: stretch;
    margin-top: 8px;
  }
  .ticket-code {
    flex: 1;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    word-break: break-all;
    background: var(--ok-soft);
    border: 1px solid var(--ok-border);
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    user-select: all;
  }
  .copy-ticket-btn {
    flex-shrink: 0;
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
    padding: 8px 14px;
    white-space: nowrap;
  }
  .copy-ticket-btn:hover:not(:disabled) {
    background: #1e40af;
    border-color: #1e40af;
  }
  .copy-ticket-btn.copied {
    background: var(--ok);
    border-color: var(--ok);
  }

  .composer {
    border-top: 1px solid var(--border);
    padding: 12px 16px;
    display: flex;
    gap: 10px;
    align-items: flex-end;
    background: #fafbfc;
  }
  .composer textarea {
    flex: 1;
    font: inherit;
    padding: 10px 12px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    font-size: 0.95rem;
    line-height: 1.45;
    resize: vertical;
    min-height: 60px;
    max-height: 160px;
  }
  .composer textarea:focus {
    outline: 2px solid #93c5fd;
    outline-offset: 1px;
    border-color: var(--accent);
  }
  .composer button.primary {
    height: 44px;
    padding: 0 18px;
  }
  .inspector-head {
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    font-weight: 700;
    font-size: 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .inspector-body {
    padding: 14px 16px;
    font-size: 0.84rem;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .kv { display: grid; grid-template-columns: 112px 1fr; gap: 6px 8px; }
  .kv .k { color: var(--muted); font-weight: 600; }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.76rem;
    font-weight: 700;
  }
  .badge.code { background: var(--ok-soft); color: var(--ok); border: 1px solid var(--ok-border); }
  .badge.llm { background: var(--warn-soft); color: var(--warn); border: 1px solid #fde68a; }
  pre {
    margin: 0;
    background: var(--code-bg);
    color: var(--code-ink);
    padding: 10px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 0.74rem;
    max-height: 240px;
  }
  .hint-bar {
    padding: 8px 16px;
    border-top: 1px solid var(--border);
    font-size: 0.79rem;
    color: var(--muted);
    background: #fff;
  }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>
      <span id="lessonTitle">Loading lesson...</span>
      <span class="skill-chip" id="skillChip">Skill</span>
    </h1>
    <div class="sub" id="lessonSub"></div>
  </div>
  <div class="controls">
    <span class="pill" id="progressPill">Ready</span>
    <span class="pill" id="turnPill">Max 3 turns / item</span>
    <span class="pill" id="backendPill">Coach: ...</span>
    <button id="guideToggleBtn" class="link-btn" type="button">How this skill works</button>
    <button id="toggleInspectorBtn" type="button">Hide Inspector</button>
    <button id="restartBtn" type="button">Restart</button>
  </div>
</header>

<section id="guideDrawer" class="guide-drawer">
  <div class="guide-card">
    <div class="guide-head">
      <h2 id="guideHeading">How this skill works</h2>
      <button id="guideCloseBtn" type="button">Close</button>
    </div>
    <p id="guideSummary" class="guide-summary"></p>
    <ul id="guideChecks" class="guide-checks"></ul>
    <div id="guideExample" class="guide-example"></div>
  </div>
</section>

<main id="layout">
  <section class="card">
    <div id="feed" class="chat-feed"></div>
    <form id="composer" class="composer">
      <textarea id="answerInput" rows="2" maxlength="1200" placeholder="Type 'read' or click Start Reading... (Enter to send, Shift+Enter for new line)" autocomplete="off"></textarea>
      <button id="sendBtn" class="primary" type="submit">Send</button>
    </form>
    <div class="hint-bar">
      Try testing: <strong>copy-pasting a sentence from the passage</strong> (triggers Yellow Card) · a <strong>true-but-off-target</strong> answer on Q1 (e.g. <em>"local news shared a bar chart"</em>) · a <strong>partial</strong> answer · missing twice for the <strong>Two-Choice weigh-in</strong> · or <strong>stop</strong> anytime.
    </div>
  </section>

  <aside id="railPanel" class="card" aria-label="Question Progress">
    <div class="rail-head">
      <span>Questions</span>
      <span id="railCount" class="rail-count">0 / 5</span>
    </div>
    <div id="questionRail" class="rail-list"></div>
  </aside>

  <aside id="inspectorPanel" class="card">
    <div class="inspector-head">
      <span>Engine Inspector (Dev View)</span>
      <span id="costBadge" class="badge code">Pure Code ($0)</span>
    </div>
    <div class="inspector-body">
      <div class="kv">
        <div class="k">FSM Phase</div><div id="insPhase">—</div>
        <div class="k">Turn Ceiling</div><div id="insTurn">0 / 3</div>
        <div class="k">Last Handler</div><div id="insHandler">—</div>
        <div class="k">Verdict / Note</div><div id="insReason">—</div>
        <div class="k">Ledger</div><div id="insLedger">done=0 | u=0 g=0 x=0 wc=0 yc=0 | an=-</div>
        <div class="k">LLM Payload</div><div id="insTokens">0 chars (not called)</div>
      </div>
      <div>
        <div style="font-weight:600;color:var(--muted);margin-bottom:4px;">Stateless Signed Token (HMAC-SHA256)</div>
        <pre id="insToken">—</pre>
      </div>
      <div>
        <div style="font-weight:600;color:var(--muted);margin-bottom:4px;">Last Coach/Grader Payload (never shown to student)</div>
        <pre id="insPayload">No LLM coach call yet.</pre>
      </div>
    </div>
  </aside>
</main>

<script>
let stateToken = null;
let activeQuestionNumber = null;
let lastStudentMessageEl = null;
const feed = document.getElementById("feed");
const input = document.getElementById("answerInput");
const sendBtn = document.getElementById("sendBtn");
const guideDrawer = document.getElementById("guideDrawer");

function scrollFeedToElement(el, offset = 12, behavior = "smooth") {
  if (!el) return;
  const feedRect = feed.getBoundingClientRect();
  const elRect = el.getBoundingClientRect();
  const targetTop = feed.scrollTop + (elRect.top - feedRect.top) - offset;
  feed.scrollTo({ top: Math.max(0, targetTop), behavior });
}

function populateSkillGuide(guide) {
  if (!guide) return;
  document.getElementById("guideHeading").textContent = guide.heading || "How this skill works";
  document.getElementById("guideSummary").textContent = guide.summary || "";
  const ul = document.getElementById("guideChecks");
  ul.innerHTML = "";
  for (const item of guide.checks || []) {
    const li = document.createElement("li");
    li.textContent = item;
    ul.appendChild(li);
  }
  const ex = guide.worked_example;
  const exDiv = document.getElementById("guideExample");
  if (ex) {
    exDiv.innerHTML = "";
    const l1 = document.createElement("div");
    l1.innerHTML = "<strong>Quick example:</strong> ";
    l1.appendChild(document.createTextNode(ex.claim));
    const l2 = document.createElement("div");
    l2.style.marginTop = "4px";
    l2.innerHTML = "<strong>What a reader checks:</strong> ";
    l2.appendChild(document.createTextNode(ex.flaw));
    exDiv.appendChild(l1);
    exDiv.appendChild(l2);
  }
}

function appendMessage(m) {
  const kind = m.kind || "tutor";
  const div = document.createElement("div");
  div.className = "msg " + (["meta", "ok", "coach", "miss", "yellow_card", "aside", "redirect", "student"].includes(kind) ? kind : "tutor");
  if (kind === "yellow_card") {
    const head = document.createElement("div");
    head.className = "yellow-card-head";
    const icon = document.createElement("span");
    icon.className = "yellow-card-icon";
    head.appendChild(icon);
    head.appendChild(document.createTextNode(m.badge || "YELLOW CARD — Copy-Paste Detected"));
    div.appendChild(head);
  } else if (kind === "aside" || kind === "redirect") {
    const head = document.createElement("div");
    head.className = "aside-head";
    head.textContent = m.badge || (kind === "aside" ? "Tutor Aside" : "Back to the Reading");
    div.appendChild(head);
  }
  div.appendChild(document.createTextNode(m.text));

  if (m.reanchor) {
    const ra = document.createElement("div");
    ra.className = "reanchor-callout";
    const rlbl = document.createElement("div");
    rlbl.className = "reanchor-label";
    rlbl.textContent = "Back to the question";
    const rbody = document.createElement("div");
    rbody.textContent = m.reanchor;
    ra.appendChild(rlbl);
    ra.appendChild(rbody);
    div.appendChild(ra);
  }

  if (m.clue) {
    const callout = document.createElement("div");
    callout.className = "clue-callout";
    const lbl = document.createElement("div");
    lbl.className = "clue-label";
    lbl.textContent = "Look back at this line";
    const body = document.createElement("div");
    body.textContent = "“" + m.clue + "”";
    callout.appendChild(lbl);
    callout.appendChild(body);
    div.appendChild(callout);
  }
  feed.appendChild(div);
  return div;
}

function renderBriefing(meta) {
  const box = document.createElement("div");
  box.className = "briefing-card";

  const kicker = document.createElement("div");
  kicker.className = "briefing-kicker";
  kicker.textContent = `What you are practicing — ${meta.skill_name}`;

  const goal = document.createElement("p");
  goal.className = "briefing-goal";
  goal.textContent = meta.learning_goal;

  const note = document.createElement("p");
  note.className = "briefing-note";
  note.textContent = "You'll read the passage in short chunks and work through 5 questions. Each question includes a hint on what to watch for, plus step-by-step coaching if you get stuck (at most 3 quick steps per question).";

  const actions = document.createElement("div");
  actions.className = "briefing-actions";

  const startBtn = document.createElement("button");
  startBtn.type = "button";
  startBtn.className = "primary";
  startBtn.textContent = "Start Reading";
  startBtn.addEventListener("click", () => {
    startBtn.disabled = true;
    submitAnswer("read", "Start Reading");
  });

  const guideBtn = document.createElement("button");
  guideBtn.type = "button";
  guideBtn.className = "link-btn";
  guideBtn.textContent = "Need a quick refresher? Open Skill Guide";
  guideBtn.addEventListener("click", () => guideDrawer.classList.add("open"));

  actions.appendChild(startBtn);
  actions.appendChild(guideBtn);
  box.appendChild(kicker);
  box.appendChild(goal);
  box.appendChild(note);
  box.appendChild(actions);
  feed.appendChild(box);
}

function renderItemView(view) {
  if (!view) return null;
  let anchorEl = null;
  if (view.passage_text) {
    const box = document.createElement("div");
    box.className = "passage-box";
    box.id = `question-anchor-${view.item_number}`;
    anchorEl = box;
    const lbl = document.createElement("div");
    lbl.className = "passage-label";
    lbl.textContent = view.passage_label;
    const body = document.createElement("div");
    body.textContent = view.passage_text;
    box.appendChild(lbl);
    box.appendChild(body);
    feed.appendChild(box);
  }
  const q = document.createElement("div");
  q.className = "question-box";
  q.id = `question-card-${view.item_number}`;
  if (!anchorEl) {
    q.dataset.anchorFallback = "true";
    anchorEl = q;
  }

  const top = document.createElement("div");
  top.className = "question-top";
  const ql = document.createElement("div");
  ql.className = "question-label";
  ql.textContent = `Question ${view.item_number} of ${view.total_items}`;
  top.appendChild(ql);

  const qb = document.createElement("div");
  qb.className = "question-prompt";
  qb.textContent = view.prompt;

  q.appendChild(top);
  q.appendChild(qb);

  if (view.watch_for) {
    const wf = document.createElement("div");
    wf.className = "watch-for";
    const strong = document.createElement("strong");
    strong.textContent = "Reading Tip: ";
    wf.appendChild(strong);
    wf.appendChild(document.createTextNode(view.watch_for));
    q.appendChild(wf);
  }

  feed.appendChild(q);
  return { anchor: anchorEl, card: q };
}

function renderTwoChoices(tc) {
  if (!tc) return null;
  const box = document.createElement("div");
  box.className = "choice-box";

  const prompt = document.createElement("div");
  prompt.className = "choice-prompt";
  prompt.textContent = tc.prompt;
  box.appendChild(prompt);

  const buttons = [];
  for (const opt of tc.options) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "choice-btn";

    const keyEl = document.createElement("span");
    keyEl.className = "choice-key";
    keyEl.textContent = opt.key;

    const txtEl = document.createElement("span");
    txtEl.textContent = opt.text;

    btn.appendChild(keyEl);
    btn.appendChild(txtEl);
    btn.addEventListener("click", () => {
      for (const b of buttons) b.disabled = true;
      submitAnswer(opt.key, `Choice ${opt.key}: ${opt.text}`);
    });
    buttons.push(btn);
    box.appendChild(btn);
  }
  feed.appendChild(box);
  return box;
}

function renderSummaryAndTicket(summary, ticket) {
  const box = document.createElement("div");
  box.className = "summary-box";

  const heading = document.createElement("strong");
  heading.textContent = "Lesson Summary & HMAC-Signed Ticket";
  box.appendChild(heading);

  if (summary) {
    const grid = document.createElement("div");
    grid.className = "summary-grid";
    const tiles = [
      [summary.unaided, "Unaided (Try 1)"],
      [summary.guided, "With Coaching (Try 2)"],
      [summary.missed, "Recorded Miss"],
      [summary.weigh_in_caught, "Caught on Weigh-In"],
    ];
    for (const [num, lbl] of tiles) {
      const tile = document.createElement("div");
      tile.className = "stat-tile";
      const n = document.createElement("div");
      n.className = "stat-num";
      n.textContent = String(num);
      const l = document.createElement("div");
      l.className = "stat-lbl";
      l.textContent = lbl;
      tile.appendChild(n);
      tile.appendChild(l);
      grid.appendChild(tile);
    }
    box.appendChild(grid);
    if (summary.yellow_cards > 0) {
      const ycNote = document.createElement("div");
      ycNote.style.fontSize = "0.82rem";
      ycNote.style.color = "#854d0e";
      ycNote.style.marginBottom = "8px";
      ycNote.textContent = `Yellow cards issued for copy-pasting: ${summary.yellow_cards}`;
      box.appendChild(ycNote);
    }
  }

  if (ticket) {
    const row = document.createElement("div");
    row.className = "ticket-row";

    const code = document.createElement("div");
    code.className = "ticket-code";
    code.textContent = ticket;

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "copy-ticket-btn";
    copyBtn.textContent = "Copy";
    copyBtn.setAttribute("aria-label", "Copy exit ticket to clipboard");
    copyBtn.addEventListener("click", async () => {
      let copied = false;
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(ticket);
          copied = true;
        }
      } catch (_) {
        copied = false;
      }
      if (!copied) {
        const tmp = document.createElement("textarea");
        tmp.value = ticket;
        tmp.setAttribute("readonly", "");
        tmp.style.position = "fixed";
        tmp.style.left = "-9999px";
        document.body.appendChild(tmp);
        tmp.select();
        tmp.setSelectionRange(0, ticket.length);
        try {
          copied = document.execCommand("copy");
        } finally {
          document.body.removeChild(tmp);
        }
      }
      copyBtn.textContent = copied ? "Copied!" : "Select & Copy";
      if (copied) copyBtn.classList.add("copied");
      setTimeout(() => {
        copyBtn.textContent = "Copy";
        copyBtn.classList.remove("copied");
      }, 2000);
    });

    row.appendChild(code);
    row.appendChild(copyBtn);
    box.appendChild(row);
  }
  feed.appendChild(box);
  return box;
}

function faceSvg(status, note) {
  const title = note || "Not started";
  // Minimalist 28x28 inline SVG faces (two eyes + calm expression; never cartoon or harsh)
  const svgs = {
    upcoming: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.6" stroke-dasharray="3 2.5"/></svg>`,
    attempt_1: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/><circle cx="10.2" cy="12" r="1.4" fill="#1d4ed8"/><circle cx="17.8" cy="12" r="1.4" fill="#1d4ed8"/><line x1="11" y1="17.5" x2="17" y2="17.5" stroke="#1d4ed8" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    attempt_2: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#eef2ff" stroke="#4338ca" stroke-width="1.8"/><path d="M8.5 9.6 L11.8 9.2" stroke="#4338ca" stroke-width="1.4" stroke-linecap="round"/><path d="M16.2 8.4 Q18 7.5 19.6 8.8" fill="none" stroke="#4338ca" stroke-width="1.4" stroke-linecap="round"/><circle cx="10.2" cy="12.5" r="1.4" fill="#4338ca"/><circle cx="17.8" cy="12.5" r="1.4" fill="#4338ca"/><path d="M10.5 18.2 L17.2 16.8" stroke="#4338ca" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    weigh_in: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#fffbeb" stroke="#b45309" stroke-width="1.8"/><circle cx="10.6" cy="12" r="1.4" fill="#b45309"/><circle cx="18.2" cy="12" r="1.4" fill="#b45309"/><path d="M10.5 17.6 Q14 16.4 17.5 17.6" fill="none" stroke="#b45309" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    unaided: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f0fdf4" stroke="#15803d" stroke-width="1.8"/><circle cx="10.2" cy="11.6" r="1.5" fill="#15803d"/><circle cx="17.8" cy="11.6" r="1.5" fill="#15803d"/><path d="M9.4 16.2 Q14 20.6 18.6 16.2" fill="none" stroke="#15803d" stroke-width="1.9" stroke-linecap="round"/></svg>`,
    guided: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/><circle cx="10.2" cy="11.8" r="1.4" fill="#0f766e"/><circle cx="17.8" cy="11.8" r="1.4" fill="#0f766e"/><path d="M10.2 16.6 Q14 19.2 17.8 16.6" fill="none" stroke="#0f766e" stroke-width="1.8" stroke-linecap="round"/></svg>`,
    miss_caught: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f1f5f9" stroke="#475569" stroke-width="1.8"/><circle cx="10.2" cy="12" r="1.4" fill="#475569"/><circle cx="17.8" cy="12" r="1.4" fill="#475569"/><path d="M10.5 17.2 Q14 18.4 17.5 16.8" fill="none" stroke="#475569" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    miss: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#fff7ed" stroke="#9a3412" stroke-width="1.8"/><path d="M8.5 9.2 L11.8 9.8" stroke="#9a3412" stroke-width="1.35" stroke-linecap="round"/><path d="M19.5 9.2 L16.2 9.8" stroke="#9a3412" stroke-width="1.35" stroke-linecap="round"/><circle cx="10.2" cy="12.4" r="1.4" fill="#9a3412"/><circle cx="17.8" cy="12.4" r="1.4" fill="#9a3412"/><path d="M9.6 18 Q11.8 16.4 14 18 Q16.2 19.6 18.4 18" fill="none" stroke="#9a3412" stroke-width="1.7" stroke-linecap="round"/></svg>`,
  };
  return svgs[status] || svgs.upcoming;
}

function scrollToQuestion(itemNumber) {
  const card = document.getElementById(`question-card-${itemNumber}`);
  if (!card) return;
  const anchor = document.getElementById(`question-anchor-${itemNumber}`) || card;
  const feedRect = feed.getBoundingClientRect();
  const anchorRect = anchor.getBoundingClientRect();
  const targetTop = feed.scrollTop + (anchorRect.top - feedRect.top) - 14;
  feed.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
  card.classList.remove("flash-focus");
  void card.offsetWidth;
  card.classList.add("flash-focus");
}

function renderQuestionRail(rail, progress) {
  const container = document.getElementById("questionRail");
  if (!container || !Array.isArray(rail)) return;
  const done = progress ? progress.done : 0;
  const total = progress ? progress.total_items : rail.length;
  document.getElementById("railCount").textContent = `${done} / ${total}`;
  container.innerHTML = "";
  for (const item of rail) {
    const unlocked = item.status !== "upcoming";
    const row = document.createElement(unlocked ? "button" : "div");
    if (unlocked) {
      row.type = "button";
      row.title = `Jump to ${item.label}`;
      row.addEventListener("click", () => scrollToQuestion(item.number));
    } else {
      row.setAttribute("aria-disabled", "true");
    }
    row.className =
      `rail-item status-${item.status}` +
      (unlocked ? " rail-link" : "") +
      (item.current ? " current" : "");

    const textCol = document.createElement("div");
    textCol.className = "rail-text";
    const lbl = document.createElement("div");
    lbl.className = "rail-label";
    lbl.textContent = item.label;
    textCol.appendChild(lbl);
    if (item.note) {
      const sub = document.createElement("div");
      sub.className = "rail-note";
      sub.textContent = item.note;
      textCol.appendChild(sub);
    }

    const face = document.createElement("div");
    face.className = "rail-face";
    face.innerHTML = faceSvg(item.status, item.note);

    row.appendChild(textCol);
    row.appendChild(face);
    container.appendChild(row);
  }
}

function updateInspector(data) {
  const ins = data.inspector || {};
  document.getElementById("lessonTitle").textContent = `${data.lesson_meta.title} (${data.lesson_meta.band_label})`;
  document.getElementById("skillChip").textContent = data.lesson_meta.skill_name;
  document.getElementById("lessonSub").textContent = data.lesson_meta.skill_frame;
  document.getElementById("backendPill").textContent = `Coach: ${ins.grader_backend || "local"}`;
  document.getElementById("progressPill").textContent =
    data.phase === "READY" ? "Ready" :
    data.phase === "DONE" ? "Finished" :
    data.phase === "STOPPED" ? "Stopped" :
    `Question ${data.progress.item_index} / ${data.progress.total_items}`;

  const turnLabel =
    data.phase === "ATTEMPT_1" ? "Try 1 of 2" :
    data.phase === "ATTEMPT_2" ? "Try 2 of 2 (Coached)" :
    data.phase === "TWO_CHOICE" ? "Turn 3 of 3 (Weigh-In)" :
    "Max 3 turns / item";
  document.getElementById("turnPill").textContent = turnLabel;

  const badge = document.getElementById("costBadge");
  if (ins.used_llm) {
    badge.className = "badge llm";
    badge.textContent = `LLM Coach (~${ins.est_tokens} tok, ${ins.latency_ms}ms)`;
  } else {
    badge.className = "badge code";
    badge.textContent = "Pure Code ($0)";
  }
  document.getElementById("insPhase").textContent = ins.phase || "—";
  document.getElementById("insTurn").textContent = `${ins.turn || 0} / ${data.max_turns || 3}`;
  document.getElementById("insHandler").textContent = ins.handler || "—";
  document.getElementById("insReason").textContent =
    (ins.verdict ? `[${ins.verdict}] ` : "") + (ins.reason || "—");
  const c = ins.counts || {done:0, u:0, g:0, x:0, wc:0, yc:0, anchor:"-"};
  document.getElementById("insLedger").textContent =
    `done=${c.done} | u=${c.u} g=${c.g} x=${c.x} wc=${c.wc} yc=${c.yc || 0} | an=${c.anchor}`;
  document.getElementById("insTokens").textContent = ins.prompt_chars
    ? `${ins.prompt_chars} chars (~${ins.est_tokens} tokens)`
    : "0 chars (not called)";
  document.getElementById("insToken").textContent = data.state_token || "—";
  if (ins.grader_payload) {
    document.getElementById("insPayload").textContent = JSON.stringify(ins.grader_payload, null, 2);
  }
}

function positionFeedAfterResponse({
  isInitial,
  prevQuestionNumber,
  firstMsgEl,
  lastFeedbackEl,
  choiceEl,
  summaryEl,
  newItemEls,
}) {
  if (isInitial) {
    feed.scrollTop = 0;
    return;
  }
  if (prevQuestionNumber !== null) {
    const qCard = document.getElementById(`question-card-${prevQuestionNumber}`);
    const focusBottomEl = choiceEl || lastFeedbackEl || summaryEl;
    if (qCard && focusBottomEl) {
      const qRect = qCard.getBoundingClientRect();
      const bRect = focusBottomEl.getBoundingClientRect();
      if ((bRect.bottom - qRect.top) <= feed.clientHeight - 20) {
        scrollFeedToElement(qCard, 12);
      } else if (lastStudentMessageEl) {
        scrollFeedToElement(lastStudentMessageEl, 12);
      } else {
        scrollFeedToElement(focusBottomEl, 12);
      }
      return;
    }
    if (qCard) {
      scrollFeedToElement(qCard, 12);
      return;
    }
  }
  if (newItemEls && newItemEls.anchor) {
    scrollFeedToElement(newItemEls.anchor, 12);
    return;
  }
  if (firstMsgEl) {
    scrollFeedToElement(firstMsgEl, 12);
  }
}

function renderResponse(data, isInitial = false) {
  const prevQuestionNumber = activeQuestionNumber;
  stateToken = data.state_token;
  if (data.skill_guide) populateSkillGuide(data.skill_guide);
  if (isInitial && data.phase === "READY") {
    renderBriefing(data.lesson_meta);
  }
  let firstMsgEl = null;
  let lastFeedbackEl = null;
  for (const m of data.messages || []) {
    const el = appendMessage(m);
    if (!firstMsgEl) firstMsgEl = el;
    if ((m.kind || "tutor") !== "meta") {
      lastFeedbackEl = el;
    }
  }
  const newItemEls = data.item_view ? renderItemView(data.item_view) : null;
  if (data.item_view) {
    activeQuestionNumber = data.item_view.item_number;
  }
  const choiceEl = data.two_choices_view ? renderTwoChoices(data.two_choices_view) : null;
  const summaryEl = (data.summary || data.ticket) ? renderSummaryAndTicket(data.summary, data.ticket) : null;
  renderQuestionRail(data.question_rail, data.progress);
  updateInspector(data);

  positionFeedAfterResponse({
    isInitial,
    prevQuestionNumber,
    firstMsgEl,
    lastFeedbackEl,
    choiceEl,
    summaryEl,
    newItemEls,
  });

  const done = data.phase === "DONE" || data.phase === "STOPPED";
  input.disabled = done;
  sendBtn.disabled = done;
  input.placeholder =
    data.phase === "READY" ? "Type 'read' or click Start Reading..." :
    data.phase === "ATTEMPT_2" ? "Try again using the highlighted clue..." :
    data.phase === "TWO_CHOICE" ? "Click Choice A or B above (or type A / B)..." :
    done ? "Lesson complete. Click Restart to try again." :
    "Type your answer...";
  if (!done) input.focus();
}

async function submitAnswer(rawValue, displayLabel = null) {
  for (const b of feed.querySelectorAll(".choice-btn, .briefing-actions button.primary")) {
    b.disabled = true;
  }
  lastStudentMessageEl = appendMessage({ kind: "student", text: displayLabel || (rawValue.trim() === "" ? "(blank)" : rawValue) });
  feed.scrollTop = feed.scrollHeight;
  input.value = "";
  sendBtn.disabled = true;
  try {
    const res = await fetch("/api/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ state_token: stateToken, answer: rawValue }),
    });
    renderResponse(await res.json());
  } finally {
    if (!input.disabled) sendBtn.disabled = false;
  }
}

async function startLesson() {
  feed.innerHTML = "";
  activeQuestionNumber = null;
  lastStudentMessageEl = null;
  guideDrawer.classList.remove("open");
  document.getElementById("insPayload").textContent = "No LLM coach call yet.";
  const res = await fetch("/api/start", { method: "POST" });
  renderResponse(await res.json(), true);
}

document.getElementById("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  await submitAnswer(input.value);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) {
      document.getElementById("composer").requestSubmit();
    }
  }
});

document.getElementById("restartBtn").addEventListener("click", startLesson);
document.getElementById("guideToggleBtn").addEventListener("click", () => {
  guideDrawer.classList.toggle("open");
});
document.getElementById("guideCloseBtn").addEventListener("click", () => {
  guideDrawer.classList.remove("open");
});
document.getElementById("toggleInspectorBtn").addEventListener("click", (e) => {
  const main = document.getElementById("layout");
  const hidden = main.classList.toggle("hide-inspector");
  e.target.textContent = hidden ? "Show Inspector" : "Hide Inspector";
});

startLesson();
</script>
</body>
</html>
"""


MAX_REQUEST_BODY_BYTES = 32768


def make_handler(engine: LessonEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_REQUEST_BODY_BYTES:
                self._send_json({"error": f"Request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)."}, status=413)
                return
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            try:
                if self.path == "/api/start":
                    self._send_json(engine.start(carry=str(body.get("carry", DEFAULT_CARRY))))
                elif self.path == "/api/step":
                    self._send_json(engine.step(body["state_token"], str(body.get("answer", ""))))
                elif self.path == "/api/verify":
                    fields = engine.signer.verify_ticket(str(body.get("ticket", "")))
                    self._send_json({"valid": True, "fields": fields})
                else:
                    self._send_json({"error": "Not found"}, status=404)
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=400)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[http] {self.address_string()} - {fmt % args}")

    return Handler


def run_cli(engine: LessonEngine) -> None:
    meta = engine.lesson["meta"]
    print(f"\n=== {meta['title']} ({meta['band_label']}) — {meta['skill_name']} ===")
    print(f"Goal: {meta['learning_goal']}")
    print(f"Coach backend: {engine.grader.backend} (type 'guide' before starting to view skill refresher)\n")
    res = engine.start()
    print("Type 'read' to begin.\n")
    while True:
        for m in res["messages"]:
            prefix = f"[{m['badge']}] " if m.get("badge") else "Coach: "
            print(f"{prefix}{m['text']}")
            if m.get("clue"):
                print(f'  [Look back at this line] "{m["clue"]}"')
        view = res.get("item_view")
        if view:
            if view.get("passage_text"):
                print(f"\n--- {view['passage_label']} ---\n{view['passage_text']}\n")
            print(f"Question {view['item_number']}/{view['total_items']}: {view['prompt']}")
            if view.get("watch_for"):
                print(f"  (Reading Tip: {view['watch_for']})\n")
        tc = res.get("two_choices_view")
        if tc:
            print(f"\n{tc['prompt']}")
            for opt in tc["options"]:
                print(f"  [{opt['key']}] {opt['text']}")
            print()
        ins = res["inspector"]
        print(f"  [engine: phase={ins['phase']} turn={ins.get('turn')}/3 handler={ins.get('handler')} llm={ins.get('used_llm')}]")
        if res.get("ticket"):
            s = res.get("summary") or {}
            print(f"\nSummary: unaided={s.get('unaided')} guided={s.get('guided')} missed={s.get('missed')} (weigh-in caught={s.get('weigh_in_caught')})")
            print(f"Signed Ticket:\n  {res['ticket']}\n")
            break
        try:
            ans = input("\nYou> ")
        except EOFError:
            break
        if ans.strip().lower() == "guide" and res.get("skill_guide"):
            g = res["skill_guide"]
            print(f"\n--- {g['heading']} ---\n{g['summary']}")
            for c in g["checks"]:
                print(f"  {c}")
            print(f"  Example: {g['worked_example']['claim']} -> {g['worked_example']['flaw']}\n")
            continue
        res = engine.step(res["state_token"], ans)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stateless guided reading coach prototype server")
    ap.add_argument("--lesson", default=str(DEFAULT_LESSON), help="Path to lesson JSON")
    ap.add_argument("--backend", default="auto", choices=["auto", "local", "local-llm", "xai", "gemini", "openrouter", "openai", "deepseek", "anthropic"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cli", action="store_true", help="Run interactively in the terminal instead of HTTP")
    args = ap.parse_args()

    load_dotenv()
    secret = os.environ.get("SESSION_SECRET") or secrets.token_hex(32)
    grader = SemanticGrader(backend=args.backend)
    signer = TokenSigner(secret=secret)
    engine = LessonEngine.from_file(args.lesson, grader=grader, signer=signer)

    if args.cli:
        run_cli(engine)
        return

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Serving '{engine.lesson['meta']['title']}' on http://{args.host}:{args.port}")
    print(f"Coach backend: {grader.backend} (set XAI_KEY / XAI_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY / ANTHROPIC_API_KEY)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
