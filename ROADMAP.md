# Roadmap — `psychic-doodle` (Guided Reading Coach v2)

Living checklist for upcoming work. Core architecture, 6-skill taxonomy, band word-count targets, and progression rules live in `README.md` and `coach/`.

## Completed Milestones
- [x] Core 3-turn FSM, copy-paste Yellow Cards, unambiguous `v5` HMAC tickets (`coach/engine.py`)
- [x] Stateless v2 Band Progression Engine + `$0` 9-persona simulator (`coach/progression.py`, `coach/simulator.py`)
- [x] Student UI: Reading Tip copy, right-hand Question Rail with minimalist SVG faces + unlocked-only jump links, one-click Copy exit ticket button (`coach/server.py`)
- [x] LearnLM PARTS prompt with strict middle/high-school persona guardrail, internal `target_grade`, Gemini `reason → verdict → student_feedback` schema ordering, and A/B benchmark (`coach/grader.py`, `coach/benchmark.py`)
- [x] Canonical 6-skill registry, band-scaled passage word-count targets, legacy audit tool, and 1 validated v5 lesson per skill (`coach/schema.py`, `coach/catalog_audit.py`, `lessons/`)

## Next Workstreams
1. **Live A/B Coach Benchmark (`gemini-2.5-flash` vs. `grok-4.3`):**
   - Run `python3 -m coach.benchmark --backends gemini,xai` to compare verdict accuracy, Attempt-1 non-leakage, middle/high-school tone, and latency before choosing the default production model.
2. **Multi-Lesson Catalog + Stateless Progression Loop in UI:**
   - Load all lessons in `lessons/`, add a lesson/skill picker and ticket-paste entry (verify previous `v5` ticket → `evaluate_progression()` → auto-route to next band/sequence, surfacing teacher flags cleanly).
   - Add a collapsible **"Full Passage"** drawer for 600–950w upper-band lessons (Bands 9–12) so students can re-read earlier chunks on synthesis questions without scrolling chat history.
3. **Validated v3 → v5 Batch Converter (`~/Work/readJson/lessons/src/` → `lessons/`):**
   - Convert clean legacy lessons that meet `BAND_WORD_TARGETS` (strictly filter out short upper-band texts; quarantine/fix the 6 `main_idea_band_5_1` char-split files and 1 duplicate-part file; upgrade all 55 legacy `cloze` items into active `short_answer` items).
   - Author/source longer Band 7–12 material meeting `coach/schema.py` targets (`420–950w`).
4. **Production Linux Deployment Stack:**
   - Target: **Linux-only behind school firewall** (macOS dev, never Windows).
   - Replace dev `ThreadingHTTPServer` with async **FastAPI/Starlette + Gunicorn/Uvicorn + `httpx`**; evaluate Gemini Context Caching for shared `SYSTEM_PROMPT + passage + skill_guide` prefix and Vertex AI vs. AI Studio for K-12 FERPA/firewall governance.
   - Require fixed `SESSION_SECRET` env var; front with **Caddy or Nginx** under **`systemd`**.
   - Confirm outbound HTTPS (port 443) to LLM API vs. self-hosted OpenAI-compatible `GRADER_BASE_URL` (vLLM / llama.cpp / Ollama).
