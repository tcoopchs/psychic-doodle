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

## Catalog & Progression Decisions (Locked)
- **Band 4 Floor (Bands 4–12):** Band 4 is the starting floor for autonomous guided-reading lessons (Band 3 readers need more focused 1-on-1 tutoring).
- **2-Wave, 12-Lesson Band Rollout (Bands 4–12, 9 bands × 12 lessons = 108 lessons total):**
  - Each band targets **12 fresh verbatim human passages = two full 6-skill horizontal rungs** (`Rung 1: seq 1–6`, `Rung 2: seq 7–12`, covering all 6 canonical skills once per rung).
  - **Wave 1 (Rung 1):** Build **54 lessons** (6 per band × 9 bands, ~$3–$4 on Runpod) to reach complete band/skill coverage and validate the live progression loop first.
  - **Wave 2 (Rung 2):** Expand by **+54 fresh lessons** (12 per band total, ~$3–$4 on Runpod) once Wave 1 is live and classroom-tested.
  - Progression updates to pair with Wave 1/2: `min_band = 4` (done), support dynamic rung length (6 during Wave 1 → 12 in Wave 2), emit a non-blocking teacher flag after Rung 1 (Lesson 6), and trigger hard `hold="rx"` only when the student exhausts all available lessons in the band.

## Next Workstreams
1. **Wave 1 Runpod 54-Lesson Generation Batch (Active — manifest approved & ready):**
   - Deploy 1× `NVIDIA H100 NVL` (`vllm/vllm-openai:v0.32.0`, `openai/gpt-oss-120b`), run `tools/lesson_factory.py` on the approved 54-slot Wave 1 manifest (`tools/wave1_sources.json`) with `--judge-backend xai --concurrency 8 --resume`, terminate the Pod immediately, validate all 54 lessons via `python3 -m coach.schema --strict-quality`, and promote to `lessons/`.
2. **Live A/B Coach Benchmark (`gemini-2.5-flash` vs. `grok-4.3`):**
   - Run `python3 -m coach.benchmark --backends gemini,xai` to compare verdict accuracy, Attempt-1 non-leakage, middle/high-school tone, and latency before choosing the default production model.
3. **Multi-Lesson Catalog + Stateless Progression Loop + `/teacher` Console in UI:**
   - Load all lessons in `lessons/`, add a lesson/skill picker and ticket-paste entry (verify previous `v5` ticket → `evaluate_progression()` → auto-route to next band/sequence, surfacing teacher flags cleanly, with dynamic 6→12 rung length support).
   - Add a stateless, PIN-protected `/teacher` console (plus in-class over-the-shoulder override) to decode exit tickets, clear holds (`hold="2d"` / `hold="rx"`), and mint HMAC-signed launch links for teacher-directed lessons/bands with zero database and zero PII.
   - Add a collapsible **"Full Passage"** drawer for upper-band lessons (Bands 9–12) so students can re-read earlier chunks on synthesis questions without scrolling chat history.
4. **Wave 2 Expansion (+54 Fresh Passages → 108 Total) & Production Linux Deployment Stack:**
   - Target: **Linux-only behind school firewall** (macOS dev, never Windows).
   - Replace dev `ThreadingHTTPServer` with async **FastAPI/Starlette + Gunicorn/Uvicorn + `httpx`**; evaluate Gemini Context Caching for shared `SYSTEM_PROMPT + passage + skill_guide` prefix and Vertex AI vs. AI Studio for K-12 FERPA/firewall governance.
   - Require fixed `SESSION_SECRET` env var; front with **Caddy or Nginx** under **`systemd`**.
   - Confirm outbound HTTPS (port 443) to LLM API vs. self-hosted OpenAI-compatible `GRADER_BASE_URL` (vLLM / llama.cpp / Ollama).
