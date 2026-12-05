# Roadmap — `psychic-doodle` (Guided Reading Coach v2)

Living checklist for upcoming work. Core architecture, 6-skill taxonomy, band word-count guardrails, and progression rules live in `README.md` and `coach/`.

## Core Content Principle (Locked)
- **100% Human-Written Verbatim Passages Only:** Every lesson's reading passage MUST come verbatim from an authentic human source (U.S. government sites like NASA/NPS/NOAA, Project Gutenberg / Wikisource public domain works, or other vetted human sources).
- **Zero LLM Authorship or Editing of Passages:** The LLM **never** writes, paraphrases, simplifies, or alters a single word of the reading text. If a human author uses jargon, it stays verbatim; if a text has too much jargon or falls outside a band's flexible length/readability envelope, we **reject/skip** that source text (or place it in a higher band) rather than altering it.
- **LLM's Role:** (1) Discover/select engaging, band-appropriate human-written texts during full catalog sourcing, and (2) author the Pass B coaching apparatus (5 varied `short_answer` items, `watch_for`, verbatim `target_clue`, rubrics, and balanced `two_choices`).

## Completed Milestones
- [x] Core 3-turn FSM, copy-paste Yellow Cards, unambiguous `v5` HMAC tickets (`coach/engine.py`)
- [x] Stateless v2 Band Progression Engine + `$0` 9-persona simulator (`coach/progression.py`, `coach/simulator.py`)
- [x] Student UI: Reading Tip copy, right-hand Question Rail with minimalist SVG faces + unlocked-only jump links, one-click Copy exit ticket button, question-top feedback scroll positioning, and `.env` auto-loading (`coach/server.py`)
- [x] LearnLM PARTS prompt with strict middle/high-school persona guardrail, internal `target_grade`, Gemini `reason → verdict → student_feedback` schema ordering, and A/B benchmark (`coach/grader.py`, `coach/benchmark.py`)
- [x] Canonical 6-skill registry, centralized shared `coach/skill_guides.json` (with optional per-lesson override), flexible band-scaled length guardrails & FK screening (`coach/schema.py`, `lessons/`)
- [x] Human-text-only, provider-agnostic, resumable Pass B lesson factory (`tools/lesson_factory.py`) + 4-passage verbatim human test manifest (`tools/human_pilot_sources.json`: O. Henry, Jack London, Frederick Douglass, NASA Science) + `.env` auto-loading + unit test suite (`tests/test_factory_and_linters.py`)
- [x] **Workstream 1 — Runpod 4-Lesson Human-Text Pilot Batch:** Verified `openai/gpt-oss-120b` (`vllm/vllm-openai:v0.32.0`, 1× `NVIDIA H100 NVL`, `$3.19/hr`, ~2.6 min wall time, `~$0.35` total run / `~$0.02–$0.04` marginal GPU cost per lesson) + `xai:grok-4.3` Stage 3 judge (`5/5/5/5` on Frederick Douglass & O. Henry) + deterministic post-processing fixes (typography normalization, compound matching, sentence-skip clue alignment, deterministic A/B key mixing).
- [x] **Workstream 2 — Wave 1 Human Source Harvesting & xAI Ranking (54/54 Slots Approved):** Built zero-dependency verbatim harvester (`tools/source_harvester.py`: NASA Space Place, NASA Climate Kids, NASA Science, NOAA Ocean Service, Frontiers for Young Minds CC BY 4.0, Wikisource PD literature/speeches/classic translations) and resumable xAI ranker (`tools/source_ranker.py`: spoiler-cliffhanger detection, lossless title/display-text normalization, URL/title deduplication). Approved 54-slot Wave 1 manifest (`Bands 4–12 × 6 skills`, `54/54` passing Stage 1 screening).
- [x] **Sandboxed Tutoring Lane & 4-Layer API Cost/Injection Guardrails (`coach/engine.py`, `coach/grader.py`, `coach/server.py`):** Added sandboxed `side_question` Tutor Asides (Hard Turn Nudge, never pollutes `previous_attempt`), capped `off_task` redirects (max 2/item), prompt-injection fence, `1,200`-char student input limit, `32 KB` HTTP POST cap, and strict `max_tokens`/`maxOutputTokens` (`350`, ceiling `600`) across all providers — verified live on `xai:grok-4.3`.
- [x] **Workstream 3 — Wave 1 54-Lesson Runpod Batch (54/54 Promoted to `lessons/`):** Generated across Bands 4–12 × 6 skills on 1× `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`vllm/vllm-openai:v0.32.0`, `openai/gpt-oss-120b`, `$1.79` total Runpod spend) + `xai:grok-4.3` independent Stage 3 judge (all 54/54 passing both `--strict-quality` and Grok-4.3).
- [x] **Workstream 4 — Multi-Lesson FastAPI Server, Stateless Progression Loop, `/teacher` Console & Linux Deploy Stack (`coach/catalog.py`, `web/`, `deploy/`):** Local-disk catalog loader (`LESSONS_DIR`), dynamic 6→12 rung progression, selectable coach backends (`xai`, `gemini`, `openrouter`, `local-llm`, `local`), collapsible non-spoiler Full Passage drawer, ticket-paste progression router, PIN-protected `/teacher` console + in-class over-the-shoulder hold override, and hardened Linux `systemd` + `Caddyfile` templates.
- [x] **Workstream 5 — Wave 2 54-Lesson Runpod Batch (108/108 Rung Lessons Live in `lessons/`):** Added `--lock-wave1` Rung 2 export (`tools/source_ranker.py`, `tools/wave2_sources.json`), harvested/ranked 54 fresh verbatim human passages (including WWI, WWII, and Livy / Tacitus / Plutarch’s *Lives* at the upper bands), generated on 1× `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`vllm/vllm-openai:v0.32.0`, `openai/gpt-oss-120b`, `$1.81` total Runpod spend) + `xai:grok-4.3` Stage 3 judge (all 54/54 passing both `--strict-quality` and Stage 3; 94/94 unit & FastAPI integration tests passing).

## Catalog & Progression Decisions (Locked)
- **Band 4 Floor (Bands 4–12):** Band 4 is the starting floor for autonomous guided-reading lessons (Band 3 readers need more focused 1-on-1 tutoring).
- **2-Wave, 12-Lesson Band Rollout (Bands 4–12, 9 bands × 12 lessons = 108 lessons total):**
  - Each band targets **12 fresh verbatim human passages = two full 6-skill horizontal rungs** (`Rung 1: seq 1–6`, `Rung 2: seq 7–12`, covering all 6 canonical skills once per rung).
  - **Wave 1 (Rung 1):** Build **54 lessons** (6 per band × 9 bands, ~$3–$4 on Runpod) to reach complete band/skill coverage and validate the live progression loop first.
  - **Wave 2 (Rung 2):** Expand by **+54 fresh lessons** (12 per band total, ~$3–$4 on Runpod) once Wave 1 is live and classroom-tested.
  - Progression updates to pair with Wave 1/2: `min_band = 4` (done), support dynamic rung length (6 during Wave 1 → 12 in Wave 2), emit a non-blocking teacher flag after Rung 1 (Lesson 6), and trigger hard `hold="rx"` only when the student exhausts all available lessons in the band.

## Next Workstreams
1. **Live A/B Coach Benchmark (`gemini-2.5-flash` vs. `grok-4.3` vs. `openrouter` / `local-llm`):**
   - Run `python3 -m coach.benchmark --backends gemini,xai` to compare verdict accuracy, Attempt-1 non-leakage, middle/high-school tone, and latency before choosing the default production model.
2. **Production School Firewall & Caching Evaluation:**
   - Evaluate Gemini Context Caching for shared `SYSTEM_PROMPT + passage + skill_guide` prefix and Vertex AI vs. AI Studio / OpenRouter / self-hosted `local-llm` for K-12 FERPA/firewall governance.
