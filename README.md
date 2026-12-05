# psychic-doodle — Guided Reading Coach (v2)

A stateless, deterministic 3-turn **Guided Reading Coach** designed as a teaching tool rather than a worksheet or test. Deterministic Python (`coach/engine.py`, `coach/progression.py`) enforces lesson pacing, copy-paste Yellow Cards, a hard 3-turn ceiling per question, Two-Choice weigh-ins, honest miss accounting, unambiguous `v5` HMAC-SHA256 signed tickets, and stateless 3-lesson band progression, while a bounded stateless LLM coach (`coach/grader.py`) evaluates short answers and tailors Coaching Nudge 1.

Zero third-party dependencies for the core engine, progression engine, simulator, and dev server (Python 3 standard library only).

## Repository Layout

```text
psychic-doodle/
├── .env.example               # Template for XAI_API_KEY, GEMINI_API_KEY, SESSION_SECRET, etc.
├── coach/
│   ├── __init__.py
│   ├── benchmark.py           # A/B LLM coach benchmark (gemini vs xai, plus offline local dry-run)
│   ├── catalog.py             # Local-disk multi-lesson catalog loader & Band/Rung slot router
│   ├── catalog_audit.py       # $0 pre-flight audit for legacy v3 source lessons
│   ├── engine.py              # Deterministic 3-turn FSM, copy-paste Yellow Cards, sandboxed Tutor Asides, HMAC v5 tokens & launch links
│   ├── grader.py              # Stateless bounded LLM coach (xai, gemini, openrouter, local-llm, local heuristic)
│   ├── progression.py         # Stateless v2 band progression engine (Band 4 floor, dynamic 6->12 rung length, orthogonal flags)
│   ├── schema.py              # Canonical 6-skill registry, band word-count/FK targets, v5 validator
│   ├── simulator.py           # $0 multi-persona ladder simulator
│   ├── skill_guides.json      # Centralized canonical 6-skill student guides
│   └── server.py              # Zero-dependency single-lesson dev server + --cli mode
├── web/
│   ├── app.py                 # Production FastAPI ASGI server (multi-lesson catalog, ticket router, /teacher console, httpx pool)
│   └── static/                # Student app (lobby, Full Passage drawer, hold override) & Teacher console UI
├── deploy/
│   ├── Caddyfile              # Reverse-proxy config for Linux behind school firewall
│   ├── RASPBERRY_PI.md        # Step-by-step Raspberry Pi 4B classroom deploy guide
│   ├── nginx/                 # Plain-HTTP Nginx template for school LAN deploys
│   └── systemd/               # Hardened systemd unit (Gunicorn + Uvicorn workers)
├── requirements-server.txt    # Optional ASGI server dependencies (core coach/ remains pure stdlib)
├── lessons/                   # Promoted v5 lessons (108 Wave 1+2 across Bands 4-12 x 12 lessons + 6 legacy exemplars)
├── tools/
│   ├── human_pilot_sources.json # 4-passage verbatim human pilot manifest
│   ├── wave1_sources.json     # Approved 54-passage Wave 1 verbatim human manifest (Bands 4-12 x 6 skills)
│   ├── wave2_sources.json     # Approved 54-passage Wave 2 verbatim human manifest (Bands 4-12 x 6 skills, incl. WWI/WWII & classics)
│   ├── source_harvester.py    # Zero-dependency verbatim harvester (NASA, NOAA, Frontiers CC BY, Wikisource PD classics & translations)
│   ├── source_ranker.py       # $0 screener + resumable xAI (grok-4.3) ranker + Wave 1/2 manifest exporter
│   └── lesson_factory.py      # Human-text-only Pass B coaching factory (Runpod vLLM / xAI / Gemini / mock) + Stage 3 judge
└── tests/
    ├── test_engine.py
    ├── test_factory_and_linters.py
    ├── test_grader_and_lessons.py
    ├── test_progression.py
    ├── test_source_harvester.py
    └── test_source_ranker.py
```

## Quick Start

### 1. Run unit tests (`$0`, offline)

```bash
python3 -m unittest discover -s tests -v
```

### 2. Run the `$0` progression simulator & coach benchmark

```bash
python3 -m coach.simulator
python3 -m coach.benchmark --backends local
# Or live A/B comparison (requires GEMINI_API_KEY and XAI_KEY / XAI_API_KEY):
# python3 -m coach.benchmark --backends gemini,xai
```

### 3. Run the full multi-lesson web server (FastAPI + `/teacher` console)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-server.txt
cp .env.example .env
# Choose GRADER_BACKEND in .env: xai | gemini | openrouter | local-llm | local | auto
# Add the matching API key (XAI_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, or LOCAL_LLM_BASE_URL)
.venv/bin/uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload
# Student app:     http://127.0.0.1:8000/
# Teacher console: http://127.0.0.1:8000/teacher  (default dev PIN: 1234)
# Health check:    http://127.0.0.1:8000/healthz
```

**Production Linux deployment (`systemd` + Caddy, local disk lessons):**

```bash
# On the Linux server at /opt/psychic-doodle:
git pull && .venv/bin/pip install -r requirements-server.txt
# Set APP_ENV=production, strong SESSION_SECRET (>= 24 chars), TEACHER_PIN, and GRADER_BACKEND in .env
sudo cp deploy/systemd/psychic-doodle.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now psychic-doodle
# After future catalog updates (e.g. Wave 2): git pull && sudo systemctl restart psychic-doodle
```

### 4. Zero-dependency dev single-lesson server & CLI mode

Without installing any third-party packages, you can still run single lessons via pure Python stdlib:

```bash
python3 -m coach.server --lesson lessons/vocab_band_4_1_0103.json --port 8000
python3 -m coach.server --cli
```

### 5. Human-Text Content Pipeline (`tools/`)

Every reading passage is **100% verbatim human-written prose** (U.S. Gov Public Domain, pre-1930 Public Domain literature/speeches/classic translations, or CC BY open science) with full attribution and license notices preserved and displayed when a lesson opens.

```bash
# 1. Harvest verbatim candidates across verified open connectors
python3 tools/source_harvester.py --out staging/harvested_candidates.json

# 2. Screen ($0) and rank candidates via xAI (grok-4.3), then export a 54-slot Wave 1 manifest (Bands 4-12)
python3 tools/source_ranker.py --candidates staging/harvested_candidates.json --cache staging/ranked_sources.jsonl --backend xai --bands 4-12 --export-manifest staging/wave1_sources.json --wave 1

# 3. Screen manifest ($0) and generate Pass B coaching items on Runpod vLLM (openai/gpt-oss-120b)
python3 tools/lesson_factory.py --screen-only --seeds staging/wave1_sources.json
python3 tools/lesson_factory.py --print-runpod-guide
```

## Core v2 Pedagogy Rails

- **Upfront skill framing + optional Skill Guide drawer:** Students see the skill and learning goal up front, with an optional collapsible 3-check guide + worked example.
- **Per-question Reading Tip (`watch_for`):** Subtle coaching cue on what to look for without giving away the answer.
- **Hard 3-turn ceiling per question:**
  1. `ATTEMPT_1` — Open try → `unaided` win or tailored Coaching Nudge 1 pointing back to `target_clue`.
  2. `ATTEMPT_2` — Coached retry → `guided` win or immediately recorded `miss` + calm explanation.
  3. `TWO_CHOICE` — Deterministic `$0` A-vs-B weigh-in → explains the evidence and advances immediately (right weigh-ins tracked separately as `wc`).
- **`true_off_target` ("both right and wrong"):** First-class verdict validating real passage facts before redirecting to `target_clue`.
- **Copy-paste Yellow Card system:** Instant `$0` passage copy detector + LLM backup. First copy-paste warns without burning the try; second copy-paste on the same item counts as a foul and advances the turn cap.
- **Sandboxed Tutor Asides (`side_question`, Hard Turn Nudge) & Off-Task Redirects (`off_task`):**
  - Honest on-target questions (*"I don't understand the question"*, *"What does 'chattel' mean?"*) are answered directly inside a visually distinct **Tutor Aside** card without spoiling `core_idea`, count as a Hard Turn Nudge (`ATTEMPT_1 → ATTEMPT_2`), and are **strictly sandboxed** (`attempt_1_text` stays empty so side Q&A never pollutes grading).
  - Off-topic comments or prompt-injection attempts receive a calm 1-sentence redirect (capped at 2 per item before burning a turn).
- **4-layer API cost & prompt-injection guardrails:** `1,200`-character student input limit (browser `maxlength` + `$0` engine gate), `32 KB` HTTP POST cap (`413`), strict `max_tokens` / `maxOutputTokens` (`350`, hard ceiling `600`) on every LLM backend, and per-item turn/redirect caps.
- **Legal source attribution & license notices:** Opening each lesson displays both `attribution` and `license` (`format_source_notice`) cleanly.
- **Unambiguous `v5` signed ticket:** Records `u`, `g`, `x`, `wc`, `yc`, exact anchor outcome (`an=u|g|x|-`), full per-question sequence (`items=uugxu`), and structured `carry` (`s1,w-,d0,m0,wc0,yc0,ld-,h-`).
- **v2 Band Progression (Band 4 floor, 5-item lesson, 3-lesson carry window):**
  - **Clear (`1`):** `u >= 4` (covers `5u`, `4u+1g`, `4u+1x`).
  - **Frustration (`0`):** `x >= 3`, or `u + g == 3` (`x == 2`) with Q1 anchor miss (`an=x`) as the tie-breaker.
  - **Instructional (`m`):** Everything else (ZPD sweet spot).
  - **Window:** `2 of 3` Clears → **UP**; `2 of 3` Frustrations → **DOWN** (even a single `x=5, wc=0` bad day requires 2-of-3); max 1 move/day; orthogonal teacher holds/flags for 2 consecutive downs, 6-lesson rung exhaustion, copy-paste habits, and recognition-vs-writing gaps.

## Canonical 6-Skill Taxonomy & Band Length Spec (`coach/schema.py`)

All future lessons follow the 6 canonical skills (`vocab`, `main_idea`, `inference`, `text_structure` [absorbing `process`], `argument_evidence`, and `craft_and_perspective` [merging `literary_text` + `authors_craft`]) and must meet band-scaled word-count targets so middle- and high-school readers build real stamina:

| Band | Word Target (Flexible Range) | Recommended Parts |
| --- | --- | --- |
| 3 | ~200 (`130–320`) | 2–4 |
| 4 | ~290 (`180–420`) | 2–4 |
| 5 | ~360 (`220–520`) | 2–4 |
| 6 | ~420 (`260–600`) | 2–4 |
| 7 | ~500 (`320–720`) | 2–5 |
| 8 | ~560 (`380–820`) | 3–5 |
| 9 | ~650 (`440–920`) | 3–5 |
| 10 | ~700 (`480–1000`) | 3–5 |
| 11 | ~780 (`520–1100`) | 3–5 |
| 12 | ~800 (`520–1200`) | 3–6 |

