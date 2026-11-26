# psychic-doodle — Guided Reading Coach (v2)

A stateless, deterministic 3-turn **Guided Reading Coach** designed as a teaching tool rather than a worksheet or test. Deterministic Python (`coach/engine.py`, `coach/progression.py`) enforces lesson pacing, copy-paste Yellow Cards, a hard 3-turn ceiling per question, Two-Choice weigh-ins, honest miss accounting, unambiguous `v5` HMAC-SHA256 signed tickets, and stateless 3-lesson band progression, while a bounded stateless LLM coach (`coach/grader.py`) evaluates short answers and tailors Coaching Nudge 1.

Zero third-party dependencies for the core engine, progression engine, simulator, and dev server (Python 3 standard library only).

## Repository Layout

```text
psychic-doodle/
├── coach/
│   ├── __init__.py
│   ├── benchmark.py      # A/B LLM coach benchmark (gemini vs xai, plus offline local dry-run)
│   ├── catalog_audit.py  # $0 pre-flight audit for legacy v3 source lessons
│   ├── engine.py         # Deterministic 3-turn FSM, copy-paste Yellow Cards, HMAC v5 tokens
│   ├── grader.py         # Stateless bounded LLM coach (LearnLM PARTS prompt + schema ordering)
│   ├── progression.py    # Stateless v2 band progression engine & orthogonal teacher flags
│   ├── schema.py         # Canonical 6-skill registry, band word-count targets, v5 validator
│   ├── simulator.py      # $0 multi-persona ladder simulator
│   └── server.py         # Dev web UI + question progress rail + Engine Inspector + --cli mode
├── lessons/
│   ├── argument_evidence_band_10_1_demo.json
│   ├── craft_and_perspective_band_12_1_0001.json
│   ├── inference_band_5_1_0001.json
│   ├── main_idea_band_4_1_0001.json
│   ├── text_structure_band_10_1_0001.json
│   └── vocab_band_4_1_0001.json
└── tests/
    ├── test_engine.py
    ├── test_grader_and_lessons.py
    └── test_progression.py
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

### 3. Run the dev web UI

Without any API key, the server runs in offline `local` heuristic mode:

```bash
python3 -m coach.server
# Or test the Band 5.1 inference lesson ("The Warm Cooler"):
python3 -m coach.server --lesson lessons/inference_band_5_1_0001.json
# Open http://127.0.0.1:8000
```

Or enable a live LLM coach by exporting one of the supported API keys:

```bash
export XAI_KEY="your-key"        # or XAI_API_KEY (default: grok-4.3)
# export GEMINI_API_KEY="..."    # default: gemini-2.5-flash
# export OPENAI_API_KEY="..."    # default: gpt-4o-mini
# export DEEPSEEK_API_KEY="..."  # default: deepseek-chat
# export ANTHROPIC_API_KEY="..." # default: claude-3-5-haiku-latest

python3 -m coach.server --port 8000
```

### 4. Run in terminal CLI mode

```bash
python3 -m coach.server --cli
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
- **Unambiguous `v5` signed ticket:** Records `u`, `g`, `x`, `wc`, `yc`, exact anchor outcome (`an=u|g|x|-`), full per-question sequence (`items=uugxu`), and structured `carry` (`s1,w-,d0,m0,wc0,yc0,ld-,h-`).
- **v2 Band Progression (5-item lesson, 3-lesson carry window):**
  - **Clear (`1`):** `u >= 4` (covers `5u`, `4u+1g`, `4u+1x`).
  - **Frustration (`0`):** `x >= 3`, or `u + g == 3` (`x == 2`) with Q1 anchor miss (`an=x`) as the tie-breaker.
  - **Instructional (`m`):** Everything else (ZPD sweet spot).
  - **Window:** `2 of 3` Clears → **UP**; `2 of 3` Frustrations → **DOWN** (even a single `x=5, wc=0` bad day requires 2-of-3); max 1 move/day; orthogonal teacher holds/flags for 2 consecutive downs, 6-lesson rung exhaustion, copy-paste habits, and recognition-vs-writing gaps.

## Canonical 6-Skill Taxonomy & Band Length Spec (`coach/schema.py`)

All future lessons follow the 6 canonical skills (`vocab`, `main_idea`, `inference`, `text_structure` [absorbing `process`], `argument_evidence`, and `craft_and_perspective` [merging `literary_text` + `authors_craft`]) and must meet band-scaled word-count targets so middle- and high-school readers build real stamina:

| Band | Word Target (Range) | Recommended Parts |
| --- | --- | --- |
| 3 | ~200 (`150–260`) | 2–3 |
| 4 | ~290 (`220–360`) | 2–3 |
| 5 | ~360 (`280–450`) | 3 |
| 6 | ~420 (`340–500`) | 3 |
| 7 | ~500 (`420–600`) | 3–4 |
| 8 | ~560 (`480–650`) | 3–4 |
| 9 | ~650 (`550–750`) | 3–4 |
| 10 | ~700 (`600–800`) | 3–4 |
| 11 | ~780 (`680–900`) | 4–5 |
| 12 | ~800 (`650–950`) | 4–5 |

