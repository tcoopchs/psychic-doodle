# Teaching Effectiveness Upgrade Plan (`psychic-doodle`)

Durable design note capturing the high-leverage teaching upgrades discussed for `psychic-doodle`. All workstreams preserve the core architecture: **stateless HMAC tokens, zero database, zero PII, 100% verbatim human-written passages, hard 3-turn ceiling per item, and `$0` deterministic rails wherever possible.**

---

## Current Status & Resume Point (2026-12-19)

- **Active Git Branch:** `feat/skill-polish-and-linter` (branched off `main`, ready to commit Workstream B)
- **Chosen Build Order:** Option 1 — **Workstream B** (Content Polish + Linters — **COMPLETE & PROMOTED**) → **Workstream A** (Interactive Reading Workbench) → **Workstream C** (Pattern Debrief + Skill-Aware Routing + `/teacher` Triage).
- **Completed (Workstream B — Promoted to `lessons/`):**
  1. Added `$0` Stage 2 linters in `coach/schema.py`:
     - `find_ungrounded_visual_refs` (catches missing-figure hallucinations like `"shown as triangles"` / `"Figure 2"`, allows passage-grounded visuals & rhetorical `"illustration"`).
     - Skipped-part / unshown-clue check (catches `q1` skipping `part_1` or `target_clue` referencing an unshown earlier part).
     - CLI skips non-lesson JSON files (e.g., `manifest.json`).
  2. Built generalized selective polish tool `tools/polish_lessons.py` covering all 6 canonical skills with tailored editorial rubrics (`argument_evidence`, `inference`, `vocab`, `craft_and_perspective`, `main_idea`, `text_structure`), `--max-tokens 32768`, `--resume`, `--bands`, and automatic repair of pre-polish linter errors.
  3. Live-tested 3 pilot lessons across `argument_evidence`, `vocab`, and `inference`, then fixed newly discovered coaching & rubric bugs before running full batches:
     - **Fixed Try-2 miss drift & A/B spoiler (`coach/grader.py`):** Added `ATTEMPT_2_ADDENDUM` (`system_prompt_for_attempt`), `turn_mode` payload field, and deterministic `$0` post-guard (`_sanitize_attempt_2_miss_feedback`) so a failed Try 2 never copies `previous_coaching`, never asks an open-ended question or points to a nonexistent `"highlighted line below"`, and always directs the student to weigh Choice A vs. B.
     - **Fixed Try-1 "Half-Question Trap" (`coach/grader.py`):** Added explicit `SYSTEM_PROMPT` guardrail requiring Try-1 nudges on `require_both_parts: true` misses to prompt for *both* required parts.
     - **Expanded `$0` refusal handling (`coach/engine.py`):** Added `"idn"`, `"dunno"`, `"no idea"`, `"i have no idea"`, `"not sure"`, `"i'm not sure"`, `"im not sure"` to `REFUSAL_WORDS`.
     - **Tuned `tools/polish_lessons.py` rubrics:** Complete yet tight `target_clue`s, balanced single-focus vs. two-part prompts, stronger Band-appropriate A/B distractors, and fair 1-clue crediting for `vocab`.
  4. Ran full 18-lesson batches (`openrouter:google/gemini-4-hydrogen`) and promoted all **54/54** lessons into `lessons/` (`passage` and `meta` 100% byte-for-byte preserved):
     - `argument_evidence`: **18/18 valid**, 81/90 items rewritten (`staging/argument_evidence_polish/REPORT.md`)
     - `inference`: **18/18 valid**, 83/90 items rewritten (`staging/inference_polish/REPORT.md`) — repaired `inference_band_8_1_0105` and `inference_band_7_1_0104`
     - `vocab`: **18/18 valid**, 86/90 items rewritten (`staging/vocab_polish/REPORT.md`) — repaired `vocab_band_4_2_0108`
  5. Verified **114/114** catalog lessons pass `python -m coach.schema --strict-quality lessons` and **107/107** unit & FastAPI tests pass (`.venv/bin/python -m unittest discover -s tests -v`).

### Next Steps
1. **Commit Workstream B** on `feat/skill-polish-and-linter` (and optionally polish `main_idea` / `text_structure` later if needed).
2. **Start Workstream A (Interactive Reading Workbench):** Lock the band-tier split first — **3-tier** (`4–6` auto-highlight / `7–9` paragraph spotlight + Spot the Line / `10–12` full-section Spot the Line) vs. **2-tier** (`4–6` vs. `7–12`).

---

## Dependency Analysis & Recommended Order

| Order | Workstream | Why Here / Coupling Notes |
| --- | --- | --- |
| **1 (Recommended First)** | **Workstream B — Skill-Rigor Content Polish** | Pure offline JSON polish + `$0` linter; zero runtime UI churn. Polishing `argument_evidence`, `inference`, and `vocab` first immediately raises teaching quality on the live app *and* produces realistic multi-segment (`...`) analytical `target_clue`s to test the Interactive Workbench against. |
| **2** | **Workstream A — Interactive Reading Workbench** | Reads `target_clue` dynamically at runtime, so code won't break if B runs later—**provided** we handle multi-segment `...` clues (`207/570` items today, more after B) and log per-item evidence/verdict diagnostics in `SessionState` from day one so C plugs right in. |
| **3** | **Workstream C — Pattern Debrief, Skill-Aware Routing & `/teacher` Class Triage** | Builds naturally on top of both: consumes the per-item error + evidence-finding log from A and routes more accurately once B makes each of the 6 skills genuinely distinct. |

> **Safe to start with Workstream A first?** Yes—nothing in B or C forces a rewrite of A as long as A (1) matches `target_clue` dynamically against rendered sentences including multi-segment `...` clues, and (2) records a compact per-item diagnostic log in `SessionState` (`verdict` + `evidence_found`) for C to consume later.

---

## Workstream A: Interactive Reading Workbench & Graduated Evidence-Finding

### Current Gap
- In `web/static/student.html` and `web/static/student.js`, the passage scrolls away inside the chat feed (with a secondary modal `passageDrawer`).
- In `coach/engine.py`, any Try-1 miss, `partial`, `true_off_target`, or refusal immediately clips `item["target_clue"]` out of the passage and hands it to the student verbatim in a chat callout box.
- **Pedagogical cost:** Students never practice scanning a 500–800 word passage to locate supporting evidence themselves—half of real middle/high-school reading comprehension.

### Target Design
1. **Side-by-Side Reading Workbench (`web/static/student.html`, `student.js`, `styles.css`):**
   - Pinned passage pane on the left (only revealed parts shown—zero spoilers), coaching thread + composer on the right, compact Question Rail preserved.
   - Render passage text into clickable sentence spans (while preserving verbatim human prose, paragraph breaks, and quotes intact).
   - Optional student-initiated personal highlight/bookmark on any sentence during `ATTEMPT_1` (never mandatory on Try 1 so strong unaided readers aren't slowed down).

2. **Graduated Scaffolding Across Attempts *and* Bands (`coach/engine.py`, `web/app.py`, `student.js`):**
   - **Try 1 (`ATTEMPT_1`) — All Bands:** Clean text, **no clue highlight**. Student answers directly.
     - **Vocab UX exception (from pilot testing):** On `skill == "vocab"` items, lightly mark/underline **only the target vocabulary word itself** right from `ATTEMPT_1` (never the surrounding context clue) so students don't waste energy hunting for one word in a 400-word passage while still doing the full context-clue / "Spot the Line" thinking.
   - **Try 2 (`ATTEMPT_2`) — Band-tiered support after Try-1 miss / `partial` / `true_off_target` / refusal:**
     - **Bands 4–6 (Supported Spotlight):** Immediately highlight `target_clue` **in place** inside the pinned passage and scroll to it (instead of clipping it out of context into chat). Student reads it in context and answers in their own words.
     - **Bands 7–9 (Paragraph Spotlight → 2-Click "Spot the Line"):** Spotlight/frame the paragraph containing `target_clue` and invite the student to click the proving sentence (`$0` deterministic check).
       - Hit → locks highlighted in green and unlocks Try-2 text box.
       - Miss twice (or click *"Show me the line"*) → smoothly reveals the exact `target_clue` highlight in place (prevents click-mining and preserves pacing).
     - **Bands 10–12 (Full-Section Hunt → Progressive Narrow):** Same 2-click "Spot the Line" across all revealed text for `show_part`, with no paragraph spotlight on Click 1.
       - Click 1 miss → narrows to the right paragraph (*"Closer — check paragraph N"*).
       - Click 2 miss (or *"Show me the line"*) → reveals `target_clue` in place.
   - **Turn 3 (`TWO_CHOICE`) — All Bands:** Keep `target_clue` softly highlighted in context inside the passage while weighing Choice A vs. B.
   - **Optional upper-band synthesis mode (future enhancement):** On Bands 8–12 Q4/Q5 synthesis items, allow/prompt *"Pin 1–2 evidence sentences + explain the connection in your own words"* to physically separate citing from reasoning and reduce copy-pasting.

3. **Multi-Segment `target_clue` Handling (`207/570` items use `...`):**
   - Split `target_clue` on `...` and match each verbatim segment to its containing sentence span(s) in the revealed passage.
   - During "Spot the Line," clicking a sentence matching **any** segment counts as finding the clue, and immediately highlights the companion segment(s) too (*"Good eye — notice how that connects to this second line"*).

4. **Zero-Cost Diagnostic Signal (`SessionState` hook for Workstream C):**
   - Track per-item `spot_outcome` (`"unaided"` / `"found_1"` / `"found_2"` / `"revealed"` / `"auto_highlight"`) alongside `attempt_1_verdict` in `SessionState` so Workstream C can distinguish *"couldn't find the evidence"* from *"found the evidence but struggled to explain it."*

### Open Decision to Lock for A
- Confirm tier split: **3-tier** (`4–6` auto-highlight / `7–9` paragraph spotlight + Spot the Line / `10–12` full-section Spot the Line) vs. **2-tier** (`4–6` auto-highlight / `7–12` Spot the Line).

---

## Workstream B: Skill-Rigor Content Polish & Ungrounded-Visual Linter

### Current Gap
Spot-checking Wave 1/2 lessons revealed the same literal-recall / rubric drift that `tools/polish_craft_lessons.py` already fixed for `craft_and_perspective` (`staging/craft_polish/REPORT.md`, 47/95 items rewritten):
- **`argument_evidence` (19 lessons):** Several lessons (e.g., `lessons/argument_evidence_band_10_1_0102.json`) ask literal two-part factual recall (*"What health threats..."*, *"How did researchers measure..."*) rather than evaluating claims, data, caveats, or tradeoffs like `lessons/argument_evidence_band_10_1_demo.json`.
- **`inference` (19 lessons):** Several lessons (e.g., `lessons/inference_band_8_1_0105.json`, `lessons/inference_band_10_2_0109.json`) ask `"what can you infer..."` about facts stated explicitly word-for-word in `target_clue`.
- **`vocab` (19 lessons):** Several lessons (e.g., `lessons/vocab_band_9_1_0101.json`) quiz terms explicitly defined in the same sentence (*"These are called iconic gestures, because..."*) rather than un-glossed Tier-2/academic words or figurative phrases inferred from context.
- **Missing-figure artifact:** `lessons/inference_band_8_1_0105.json` (`q3`) references `"shown as triangles"` from a diagram in the original *Frontiers for Young Minds* article that does not exist in the text passage.

### Target Design
1. **Deterministic `$0` Ungrounded-Visual Linter (`coach/schema.py`):**
   - Flag any item prompt, `core_idea`, `coaching_guidance`, `miss_explanation`, or `two_choices` referencing visual artifacts (`figure`, `diagram`, `chart`, `graph`, `illustration`, `shown as`, `triangles`, etc.) when those terms do not appear in `lesson["passage"]`.
2. **Generalized Selective Polish Tool (`tools/polish_lessons.py`, evolved from `tools/polish_craft_lessons.py`):**
   - Parameterized by `--skill argument_evidence|inference|vocab` (and optionally `main_idea`, `text_structure`).
   - Preserves all hard invariants:
     - `lesson["passage"]` and `lesson["meta"]` remain byte-for-byte identical.
     - Already-rigorous items remain byte-for-byte identical.
     - Coupled fields (`prompt`, `watch_for`, `target_clue`, `coaching_guidance`, `grading`, `two_choices`) rewritten together as one coherent unit.
     - Every lesson passes `validate_v5_lesson(..., strict_length=True, strict_quality=True)`.
     - Outputs staged in `staging/<skill>_polish/` with a full before/after `REPORT.md` for human review before promotion to `lessons/`.
   - **Skill-specific editorial rules:**
     - `argument_evidence`: Keep Q1 accessible (anchoring claim/evidence); push Q2–Q5 into evidence evaluation, methodological limits, comparisons, tradeoffs, and synthesis.
     - `inference`: Require at least one genuine unstated logical step (connecting two facts, inferring motive/consequence/assumption) while remaining unambiguously anchored in `target_clue`.
     - `vocab`: Target un-glossed Tier-2/academic words, domain terms, or figurative phrases where surrounding syntax, contrast, or examples must be used to determine meaning.

---

## Workstream C: End-of-Lesson Pattern Debrief, Skill-Aware Routing & `/teacher` Class Triage

### Current Gap
- **Inside a lesson (`coach/engine.py`):** `_advance_or_finish` wipes per-item `attempt_1_verdict` / `attempt_1_feedback` on every question. On `DONE`, the student sees four raw numbers (`u / g / x / wc`) and a hash string—feeling like a quiz grade rather than a coaching debrief.
- **Across lessons (`coach/progression.py`, `coach/catalog.py`):** `CarryState` (`s1,w-,d0,m0,wc0,yc0,ld-,h-`) is completely **skill-blind**. A student can clear 2 easy skills (`vocab`, `main_idea`) and move up without demonstrating `inference` or `argument_evidence`, OR struggle on 1 skill (`inference`) at Band 8 and get demoted to Band 7 text difficulty instead of getting targeted `inference` practice at Band 8.
- **Teacher console (`web/static/teacher.js`, `web/app.py`):** Batch-pasting exit tickets in `/teacher` prints individual student cards with no class-wide aggregation of skill or habit bottlenecks.

### Target Design (100% Stateless, Zero DB, Zero PII)
1. **End-of-Lesson Coach's Habit Debrief (`coach/engine.py`, `coach/grader.py`, `student.js`):**
   - Persist a compact 5-entry `item_diagnostics` list in `SessionState` (per item: `attempt_1_verdict`, `final_outcome`, `spot_outcome` from A, `weigh_in_caught`, `yellow_cards`).
   - On `DONE`, produce a concise 2–3 sentence **Coach's Takeaway** naming the student's recurring reading habit from that lesson (e.g., *"Twice today you pulled a true fact from the paragraph that answered a different question (`true_off_target`), and once you stopped after the first half of a two-part prompt. Next lesson, check your draft against the exact verb in the question before sending."*)—with a deterministic `$0` template fallback when `backend == "local"`.
   - Optionally include a brief, low-friction 1-line student reflection prompt (*"One thing to watch next time"*), keeping it optional/non-blocking.

2. **Compact 6-Skill Health Vector in `CarryState` (`coach/progression.py`, `coach/catalog.py`, `web/app.py`):**
   - Extend `CarryState` (backward-compatible parser for existing tickets) with a 6-character skill status vector (e.g., `sk=1m0---` mapped in canonical skill order: `vocab`, `main_idea`, `inference`, `text_structure`, `argument_evidence`, `craft_and_perspective`).
   - **Skill-aware routing rules:**
     - If a student has frustration (`0`) isolated to 1–2 skills while clearing (`1`) other skills at the current band, prioritize **Rung 2 of the weak skill at the same band** (and raise a teacher diagnostic note like `skill_bottleneck:inference`) rather than dropping their overall text-complexity band prematurely.
     - Require clearing at least **2 distinct skills** (already naturally satisfied in sequential rungs, enforced even if teacher/student selects starting lessons) before promoting UP.

3. **5-Second Classroom Triage in `/teacher` (`web/app.py`, `web/static/teacher.js`, `teacher.html`):**
   - When a teacher pastes a batch of exit tickets (e.g., 20–30 students from one class period) into `/teacher`, render a **Class Triage Summary** above the individual cards:
     - **Skill breakdown:** Pass/instructional/frustration counts per canonical skill.
     - **Habit & flag rollup:** Counts of `recognition_vs_writing_gap`, `copy_paste_habit`, `teacher_hold_two_downs`, `teacher_hold_rung_exhausted`, plus common miss/error patterns.
     - One-click grouping/filtering (e.g., *"Show held students"*, *"Show writing-gap students"*) so a teacher can plan a 5-minute targeted mini-lesson in seconds.
