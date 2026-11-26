# psychic-doodle — Guided Reading Coach (v2)

A stateless, deterministic 3-turn **Guided Reading Coach** designed as a teaching tool rather than a worksheet or test. Deterministic Python (`coach/engine.py`) enforces lesson pacing, copy-paste Yellow Cards, a hard 3-turn ceiling per question, Two-Choice weigh-ins, honest miss accounting, and HMAC-SHA256 signed session/completion tokens, while a bounded stateless LLM coach (`coach/grader.py`) evaluates short answers and tailors Coaching Nudge 1.

Zero third-party dependencies for the core engine and dev server (Python 3 standard library only).

## Repository Layout

```text
psychic-doodle/
├── coach/
│   ├── __init__.py
│   ├── engine.py         # Deterministic 3-turn FSM, copy-paste Yellow Cards, HMAC v4 tokens
│   ├── grader.py         # Stateless bounded LLM coach (xai, gemini, openai, deepseek, anthropic, local)
│   └── server.py         # Dev web UI + Engine Inspector + --cli mode
├── lessons/
│   └── argument_evidence_band_10_1_demo.json
└── tests/
    └── test_engine.py
```

## Quick Start

### 1. Run unit tests (`$0`, offline)

```bash
python3 -m unittest discover -s tests -v
```

### 2. Run the dev web UI

Without any API key, the server runs in offline `local` heuristic mode:

```bash
python3 -m coach.server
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

### 3. Run in terminal CLI mode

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
