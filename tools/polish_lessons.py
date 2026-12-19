#!/usr/bin/env python3
"""Provider-agnostic selective skill-rigor polish tool for Guided Reading Coach v5 lessons.

Generalizes tools/polish_craft_lessons.py across all 6 canonical skills with tailored
editorial rubrics—especially targeting literal-recall drift in `argument_evidence`,
`inference`, and `vocab`, plus missing-figure hallucinations caught by the Stage 2
ungrounded-visual linter.

Guarantees:
  1. Selective, surgical rewrites: already-rigorous items stay byte-for-byte identical.
  2. Verbatim integrity: `lesson["passage"]` and `lesson["meta"]` stay byte-for-byte identical.
  3. Coupled-field coherence: every rewritten item updates `prompt`, `watch_for`,
     `target_clue`, `coaching_guidance`, `grading`, and `two_choices` together.
  4. Strict validation: every output passes `validate_v5_lesson(..., strict_length=True, strict_quality=True)`.
  5. Safe staging: outputs go to `staging/<skill>_polish/` with a before/after `REPORT.md`
     so every change can be reviewed before promoting into `lessons/`.

Examples:
  # Dry run to list target lessons for argument_evidence
  python3 tools/polish_lessons.py --skill argument_evidence --dry-run

  # Pilot 3 lessons across argument_evidence, inference, and vocab via OpenRouter
  python3 tools/polish_lessons.py \\
      --lesson argument_evidence_band_10_1_0102 \\
      --lesson inference_band_8_1_0105 \\
      --lesson vocab_band_9_1_0101 \\
      --backend openrouter --model google/gemini-2.5-pro \\
      --out-dir staging/skill_polish_pilot

  # Full resumable pass for one skill
  python3 tools/polish_lessons.py --skill argument_evidence --backend openrouter --resume
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.catalog import parse_rung_seq
from coach.grader import load_dotenv
from coach.schema import CANONICAL_SKILLS, validate_v5_lesson
from tools.lesson_factory import (
    LLMClient,
    _ensure_mixed_two_choices_keys,
    _sanitize_item_typography,
    _tidy_verbatim_clues,
)

LESSONS_DIR = REPO_ROOT / "lessons"
STAGING_DIR = REPO_ROOT / "staging"

SHARED_COUPLED_RULES = """CRITICAL COUPLED-FIELD RULES FOR EVERY REWRITTEN ITEM:
When you rewrite an item, you MUST update ALL coupled fields together as one coherent unit:
1. Keep `id` and `type` ("short_answer") identical to the original item. Keep `show_part` identical UNLESS `existing_linter_errors_to_fix` reports that `q1` skips `part_1` or a `target_clue` references an unshown earlier part—in which case repair `show_part` monotonically starting from `part_1` so every referenced part is actually shown to the student before being tested.
2. Keep `target_clue` copied **character-for-character verbatim** from the passage text up to `show_part` (you may join two verbatim excerpts with ` ... ` when connecting two pieces of evidence or a claim and caveat). Never modify the passage itself.
   - **Completeness:** `target_clue` MUST contain **every** textual detail required by `core_idea` and `coaching_guidance` (never clip off a required example or detail that the rubric demands).
   - **Tightness:** Keep `target_clue` surgical — typically 1-3 proving sentences (or 2 short ` ... `-joined excerpts totaling ~2-4 sentences). Do NOT dump an entire paragraph (4+ consecutive sentences) into `target_clue` when 1-2 tighter sentences prove the answer; focused clues are essential for upcoming "Spot the Line" evidence-finding.
3. NEVER reference figures, diagrams, charts, graphs, captions, or visual symbols (e.g., "Figure 2", "shown as triangles", "the diagram shows") unless those exact words appear in the passage text itself.
4. Vary question stems and cognitive load across Q1-Q5 so the lesson reads like a skilled human teacher, never repetitive boilerplate. Do NOT make all 5 items double-barreled two-part (`require_both_parts: true`) prompts when a crisp single-focus analytical question fits better — aim for a balanced mix across Q1-Q5 so students aren't fatigued into dropping second clauses.
5. Calibrate sentence clarity to `meta.target_grade` while maintaining a respectful middle/high-school register (Grades 6-12; never babyish or patronizing).
6. `watch_for` (Reading Tip): Point the student toward what kind of textual move or contrast to notice WITHOUT stating, paraphrasing, or leaking `core_idea`.
7. `coaching_guidance`: Accurately describe the actual wording and reasoning move in `target_clue`, and tell the coach how to guide a student toward the reasoning without spoiling `core_idea`. Avoid nitpicky over-requirements (such as demanding two redundant synonyms when one clear passage clue proves understanding).
8. `grading.core_idea` & `grading.accept_ideas` (2-3 varied student paraphrases): Credit genuine understanding of the target reading skill in plain student language—not just parroting words already in the prompt.
9. `grading.key_concepts`: 1-2 groups (at least 2 if `require_both_parts: true`). Put concise 1-2 word student concept stems drawn from `core_idea` and `accept_ideas` (NOT long passage quotes) so `core_idea` and paraphrases pass the local heuristic cleanly while a generic non-answer and the wrong `two_choices` option do NOT pass as correct. Avoid putting generic words from the prompt or from the wrong distractor into `terms`.
10. `grading.true_off_target_examples` (at least 1 real detail from that part of the passage that is true yet doesn't answer the specific question) and `grading.not_required` (1-2 full-phrase details, >= 4 chars each).
11. `grading.confirm` & `grading.miss_explanation`: Concise, accurate, aligned to the rewritten stem and evidence.
12. `two_choices`:
    - Test the target reading move (evidence evaluation, inference step, context-clue meaning, or craft mechanism) rather than an obvious strawman.
    - Keep Option A and Option B roughly balanced in length (within 1.8x word count, strictly <= 2.2x).
    - Make the wrong option a genuinely plausible misreading grounded in details from the passage—never cartoonish or absurd.
    - Keep a mix of `"A"` and `"B"` for `correct_key` across Q1-Q5.
13. Use standard ASCII hyphens (`-`) and ordinary spaces in item copy (never Unicode non-breaking hyphens or narrow no-break spaces).

OUTPUT CONTRACT:
Return ONLY valid JSON with these exact top-level keys:
{
  "changes": [
    {
      "id": "q2",
      "reason": "<1 concise sentence explaining why this item needed rewriting>",
      "item": { ... full replacement v5 short_answer item object ... }
    }
  ],
  "unchanged": [
    {
      "id": "q1",
      "reason": "<brief note why this item already meets the skill bar>"
    }
  ]
}
If NO items in the lesson need changes, return `"changes": []` and list all 5 ids in `"unchanged"`."""

SKILL_RUBRICS: dict[str, str] = {
    "argument_evidence": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `argument_evidence` (Evaluating Claims & Evidence).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Eliminate "literal factual recall disguised as argument analysis" so students genuinely practice evaluating claims, evidence, methodology, caveats, tradeoffs, and counter-evidence—while leaving already-rigorous items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. LITERAL FACT-RETRIEVAL DRIFT (especially on Q2-Q5):
   - The prompt simply asks the student to list facts or restate a definition ("What health threats does the passage list?", "Describe the two steps the researchers took") without asking HOW evidence supports, qualifies, limits, or complicates a claim.
   - FIX: Pivot the stem to the **claim-evidence relationship** actually present in that part of the text:
     * How does a specific statistic, comparison, or example support (or fail to fully prove) the author's/speaker's claim?
     * What caveat, limitation, confounding factor, or environmental/practical tradeoff does the text acknowledge that complicates a simple solution?
     * Why does the author include a specific piece of evidence or contrasting case right here—what claim does it test or strengthen?
     * On Q5 (`show_part: "all"`), ask the student to synthesize a claim alongside its key qualification, tradeoff, or strongest supporting evidence across parts.
   - Note on Q1: Q1 serves as the lesson's progression anchor. Q1 SHOULD stay accessible—anchoring the main claim and the primary evidence cited for it—so only rewrite Q1 if it is pure trivia disconnected from claims/evidence or fails quality rules.
   - Avoid forcing all 5 items to be two-part questions: mix in 1-2 sharp single-focus evaluation items (e.g., evaluating one caveat, limitation, or methodological choice) alongside two-part synthesis/comparison items.
2. UNGROUNDED CLAIMS, WEAK DISTRACTORS, OR VISUAL ARTIFACTS:
   - Never invent flaws or counterarguments that aren't grounded in the passage; evaluate the actual claims, evidence, comparisons, and caveats present in the text.
   - Make wrong `two_choices` options genuinely plausible at `meta.target_grade` (avoid obviously backwards claims like saying low-density cities lack space for parks).
   - Fix any ungrounded figure/diagram references, leaky `watch_for`, inaccurate `coaching_guidance`, or cartoonish `two_choices` distractors.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already tests how evidence supports, qualifies, limits, or tests a claim (including an accessible Q1 claim+evidence anchor), has accurate coaching guidance, and has a plausible, balanced A/B weigh-in.""",
    "inference": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `inference` (Making Inferences).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Eliminate "explicit lookup disguised as inference" and ungrounded visual/figure hallucinations so students genuinely practice making text-backed inferential leaps—while leaving already-strong inference items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. EXPLICIT LITERAL LOOKUP DISGUISED AS INFERENCE:
   - The prompt asks "What can you infer about X?" or "Why does X happen?", yet `target_clue` explicitly states the exact answer word-for-word (e.g., asking what you can infer about a character's values when the passage literally lists "she wanted cleanliness, promptness, and honesty", or asking why order is forgotten when the next sentence literally says "This is because we extract only the important moments").
   - FIX: Rewrite the item so the student must take **at least one genuine unstated logical step** anchored in explicit clues:
     * Connect two details across sentences or parts (joining them with ` ... ` in `target_clue` when helpful) to deduce an unstated cause, motive, attitude, priority, or consequence.
     * Infer what an action, metaphor, comparison, or contrast implies about a person, situation, or scientific mechanism without the text spelling out that conclusion verbatim.
     * Apply a principle explained in the text to an unstated implication or comparison directly supported by the passage.
   - Keep every inference **unambiguously anchored** in `target_clue` so a thoughtful reader reaches the same core conclusion (never open-ended speculation).
2. MISSING-FIGURE / VISUAL HALLUCINATIONS OR RUBRIC BUGS:
   - Rewrite any item that mentions diagrams, figures, or visual markers absent from the text (e.g., "shown as triangles"), leaks `core_idea` into `watch_for`, or uses a cartoonish wrong option in `two_choices`.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already requires a genuine, text-backed unstated logical step (not verbatim lookup), has zero missing-figure references, and has clean coaching guidance and balanced, plausible A/B options.""",
    "vocab": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `vocab` (Word Meaning in Context).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Eliminate "copy-the-inline-definition" items where the passage literally hands the student a glossary definition right next to the term, and focus students on genuinely deducing word or phrase meaning from surrounding context clues—while leaving strong items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. EXPLICIT INLINE GLOSSARY LOOKUP:
   - The prompt asks what a term means when the passage explicitly defines it in the same sentence with a formulaic gloss (e.g., "These are called iconic gestures, because they create a picture" or "X, which means Y"), so the student only has to copy the gloss rather than infer meaning from context.
   - FIX: Pick an **un-glossed Tier-2 academic word, domain-specific/multiple-meaning use of a familiar word (e.g., "illustrate" meaning visually demonstrate rather than draw), or figurative phrase** in that same `show_part` appropriate to `meta.target_grade`, where surrounding actions, contrasts, examples, or cause-effect clues reveal its meaning—and ask what the word/phrase means in context and which textual clue shows it.
   - If a short part genuinely has no better un-glossed target word, rewrite the question so the student must apply the term's context meaning to distinguish a concrete example or explain how a specific surrounding action/example pins down its meaning (not merely copying the "because..." definition clause).
   - **Fair clue crediting & complete `target_clue`:** Unless the prompt explicitly asks for *two* clues, write `core_idea` and `coaching_guidance` to accept **one clear, accurate supporting context clue** from the passage alongside the word's meaning (do NOT penalize a student for omitting a second near-identical clue). Always verify `target_clue` includes the complete sentence(s) containing the example or detail required by `core_idea`.
2. TRIVIAL DISTRACTORS, LEAKY TIPS, OR MISSING-FIGURE ARTIFACTS:
   - Rewrite any item whose `two_choices` wrong option is obviously absurd, whose `watch_for` leaks the definition, or whose rubric references missing visual figures.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already asks the student to deduce an un-glossed word, contextual nuance, or figurative phrase from genuine surrounding clues (actions, contrast, examples, syntax), with clean coaching guidance and plausible A/B distractors.""",
    "craft_and_perspective": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `craft_and_perspective` (Author's Craft, Character & Perspective).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Fix the "guess-the-rubric-adjective" flaw in Author's Craft questions while leaving already-strong items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. UNANCHORED TONE / EFFECT / FUNCTION STEM:
   - The prompt asks an open-ended question ("What does X reveal about tone?", "What effect does X have?") where a student could legitimately name a different tone/effect, yet the rubric only accepts one narrow label.
   - FIX: Anchor the prompt to the target tone, effect, perspective, or contrast and ask HOW the author's specific craft choice creates that effect.
2. INACCURATE OR LEAKY COACHING / MISSING-FIGURE ARTIFACTS / EXCERPT VIOLATION:
   - Fix misdescribed punctuation/wording, leaked `core_idea`, facts from later parts beyond `show_part`, or ungrounded visual references.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already anchored to the target effect/tone/mechanism with accurate coaching guidance and balanced, plausible A/B options.""",
    "main_idea": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `main_idea` (Central Idea & Summarizing).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Ensure items test genuine central-idea synthesis ("umbrella" ideas covering a section or whole passage) rather than isolated trivia details—while leaving already-strong items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. ISOLATED DETAIL TRIVIA DISGUISED AS MAIN IDEA:
   - The prompt quizzes a minor side fact or single example without connecting it to the section's or passage's overarching point.
   - FIX: Rewrite to test the governing idea of the section/passage, or how a key example/detail develops the central idea.
2. UNGROUNDED VISUAL REFERENCES, LEAKY TIPS, OR WEAK A/B DISTRACTORS:
   - Ensure the wrong A/B option is a realistic "too narrow (one detail)" or "too broad / unsupported" misreading rather than a cartoonish falsehood.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already tests umbrella central ideas or detail-to-central-idea synthesis with accurate coaching and balanced A/B options.""",
    "text_structure": """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `text_structure` (Text Structure, Sequence & Cause-Effect).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Ensure items test how parts, stages, sequences, or cause-and-effect links actually function and depend on one another—rather than isolated fact lookup—while leaving already-strong items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. STATIC FACT LOOKUP WITHOUT STRUCTURAL / CAUSAL LINK:
   - The prompt asks for an isolated fact without testing sequence, dependency, comparison/contrast, problem-solution, or downstream cause-and-effect.
   - FIX: Rewrite to test how one step enables the next, why the author structures a transition/contrast in a specific way, or what breaks downstream if a step changes.
2. UNGROUNDED VISUAL REFERENCES, LEAKY TIPS, OR WEAK A/B DISTRACTORS:
   - Fix any missing-figure references, leaky `watch_for`, or unbalanced/cartoonish A/B distractors.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already tests genuine structural relationships, sequencing, or cause-effect chains with accurate coaching and plausible A/B options.""",
}


def build_system_prompt(skill: str) -> str:
    if skill not in SKILL_RUBRICS:
        raise ValueError(f"Unsupported skill {skill!r}; expected one of {sorted(SKILL_RUBRICS)}")
    return f"{SKILL_RUBRICS[skill]}\n\n{SHARED_COUPLED_RULES}"


def build_client(
    *,
    backend: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> LLMClient:
    if backend == "openrouter":
        resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not resolved_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in environment or .env")
        resolved_model = model or os.environ.get("OPENROUTER_MODEL", "google/gemini-4-hydrogen")
        resolved_url = base_url or os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        return LLMClient(
            backend="openai-compat",
            model=resolved_model,
            base_url=resolved_url,
            api_key=resolved_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if backend == "xai":
        resolved_key = api_key or os.environ.get("XAI_API_KEY") or os.environ.get("XAI_KEY", "")
        if not resolved_key:
            raise RuntimeError("XAI_API_KEY is not set in environment or .env")
        resolved_model = model or os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
        return LLMClient(
            backend="xai",
            model=resolved_model,
            base_url=base_url,
            api_key=resolved_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    return LLMClient(
        backend=backend,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )


def apply_changes_to_lesson(
    original: dict[str, Any],
    changes: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Splice item rewrites into a deep copy while locking untouched items, passage, and meta."""
    updated = copy.deepcopy(original)
    by_id = {it["id"]: idx for idx, it in enumerate(updated["items"])}
    applied_records: list[dict[str, Any]] = []

    for entry in changes:
        if not isinstance(entry, dict):
            continue
        item_id = entry.get("id")
        new_item = entry.get("item")
        reason = str(entry.get("reason", "")).strip()
        if item_id not in by_id or not isinstance(new_item, dict):
            raise ValueError(f"Invalid change entry for id={item_id!r}")

        orig_item = original["items"][by_id[item_id]]
        cleaned = _sanitize_item_typography(
            {k: v for k, v in new_item.items() if k != "upgraded_from_cloze"},
            _skip_key="target_clue",
        )
        cleaned["id"] = orig_item["id"]
        cleaned["type"] = "short_answer"
        valid_parts = set(original.get("passage", {}).keys()) | {"all"}
        if cleaned.get("show_part") not in valid_parts:
            cleaned["show_part"] = orig_item["show_part"]

        updated["items"][by_id[item_id]] = cleaned
        applied_records.append(
            {
                "id": item_id,
                "reason": reason,
                "before_prompt": orig_item.get("prompt", ""),
                "after_prompt": cleaned.get("prompt", ""),
                "before_clue": orig_item.get("target_clue", ""),
                "after_clue": cleaned.get("target_clue", ""),
                "before_core_idea": orig_item.get("grading", {}).get("core_idea", ""),
                "after_core_idea": cleaned.get("grading", {}).get("core_idea", ""),
                "before_coaching": orig_item.get("coaching_guidance", ""),
                "after_coaching": cleaned.get("coaching_guidance", ""),
                "before_two_choices": orig_item.get("two_choices", {}),
                "after_two_choices": cleaned.get("two_choices", {}),
            }
        )

    _tidy_verbatim_clues(updated)
    _ensure_mixed_two_choices_keys(updated)

    if updated["passage"] != original["passage"]:
        raise AssertionError("Verbatim integrity violation: lesson['passage'] was modified!")
    if updated["meta"] != original["meta"]:
        raise AssertionError("Metadata integrity violation: lesson['meta'] was modified!")
    return updated, applied_records


def polish_one_lesson(
    lesson_path: Path,
    client: LLMClient,
    out_dir: Path,
    *,
    max_retries: int = 2,
) -> dict[str, Any]:
    original = json.loads(lesson_path.read_text(encoding="utf-8"))
    lesson_id = original["lesson_id"]
    skill = str(original["meta"].get("skill", ""))
    system_prompt = build_system_prompt(skill)
    t0 = time.perf_counter()

    # Run pre-polish linter to highlight any existing Stage 2 issues (e.g., ungrounded visuals)
    pre_report = validate_v5_lesson(original, strict_length=True, strict_quality=True)

    user_payload: dict[str, Any] = {
        "task": (
            f"Audit all 5 items in this {skill} ({CANONICAL_SKILLS.get(skill, skill)}) lesson "
            "and return ONLY the items that need skill-rigor, grounding, or rubric/coaching repair."
        ),
        "lesson_id": lesson_id,
        "meta": original["meta"],
        "passage": original["passage"],
        "items": original["items"],
    }
    if pre_report.errors:
        user_payload["existing_linter_errors_to_fix"] = list(pre_report.errors)

    user_prompt = json.dumps(user_payload, indent=2, ensure_ascii=False)

    tokens_in = 0
    tokens_out = 0
    last_errors: list[str] = []
    updated: dict[str, Any] | None = None
    applied: list[dict[str, Any]] = []
    unchanged_notes: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 2):
        prompt_to_send = user_prompt
        if last_errors:
            repair_payload = {
                "task": (
                    "Your previous JSON rewrite failed strict v5 validation. Fix ONLY the validation errors "
                    "below while preserving strong skill alignment and coupled-field coherence."
                ),
                "validation_errors": last_errors,
                "original_lesson": user_payload,
                "previous_candidate_items": updated["items"] if updated else original["items"],
            }
            prompt_to_send = json.dumps(repair_payload, indent=2, ensure_ascii=False)

        if client.backend == "mock":
            # Deterministic offline no-op / pass-through for unit tests
            data = {
                "changes": [],
                "unchanged": [{"id": it["id"], "reason": "mock unchanged"} for it in original["items"]],
            }
            tokens_in += 100
            tokens_out += 50
        else:
            resp = client.call_json(system_prompt, prompt_to_send)
            tokens_in += resp.tokens_in
            tokens_out += resp.tokens_out
            data = resp.data

        changes = data.get("changes", [])
        unchanged_notes = data.get("unchanged", [])
        if not isinstance(changes, list):
            last_errors = ["Top-level 'changes' must be a JSON array."]
            continue

        try:
            candidate, applied_records = apply_changes_to_lesson(original, changes)
        except Exception as exc:
            last_errors = [f"apply_changes error: {exc}"]
            continue

        report = validate_v5_lesson(candidate, strict_length=True, strict_quality=True)
        if report.ok:
            updated = candidate
            applied = applied_records
            last_errors = []
            break
        updated = candidate
        last_errors = list(report.errors)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if last_errors or updated is None:
        return {
            "lesson_id": lesson_id,
            "skill": skill,
            "ok": False,
            "errors": last_errors,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "elapsed_ms": elapsed_ms,
        }

    out_path = out_dir / f"{lesson_id}.json"
    out_path.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "lesson_id": lesson_id,
        "skill": skill,
        "band": original["meta"].get("band_label", ""),
        "title": original["meta"].get("title", ""),
        "ok": True,
        "pre_linter_errors": list(pre_report.errors),
        "changed_count": len(applied),
        "changed_ids": [r["id"] for r in applied],
        "applied": applied,
        "unchanged": unchanged_notes,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "elapsed_ms": elapsed_ms,
    }


def write_report(results: list[dict[str, Any]], out_dir: Path, model_label: str, title_label: str) -> Path:
    ok_results = [r for r in results if r.get("ok")]
    lines: list[str] = [
        f"# {title_label} — Selective Skill Polish Report",
        "",
        f"- **Model:** `{model_label}`",
        f"- **Lessons processed:** {len(results)}",
        f"- **Passed strict v5 validation:** {len(ok_results)}/{len(results)}",
        f"- **Total items rewritten:** {sum(r.get('changed_count', 0) for r in ok_results)}/{len(ok_results) * 5}",
        f"- **Total tokens:** {sum(r.get('tokens_in', 0) for r in results):,} in / {sum(r.get('tokens_out', 0) for r in results):,} out",
        "",
    ]

    for r in sorted(results, key=lambda x: (x.get("skill", ""), x["lesson_id"])):
        lid = r["lesson_id"]
        if not r.get("ok"):
            lines.append(f"## FAIL `{lid}`")
            for err in r.get("errors", []):
                lines.append(f"- {err}")
            lines.append("")
            continue

        changed = r.get("applied", [])
        skill_lbl = CANONICAL_SKILLS.get(r.get("skill", ""), r.get("skill", ""))
        lines.append(f"## `{lid}` ({r.get('band', '')} · {skill_lbl}) — {r.get('title', '')} [{len(changed)}/5 rewritten]")
        if r.get("pre_linter_errors"):
            lines.append(f"- **Pre-polish linter issues resolved:** {'; '.join(r['pre_linter_errors'])}")
        if not changed:
            lines.append("_All 5 items left unchanged._")
            lines.append("")
            continue

        for c in changed:
            lines.append(f"### `{c['id']}` — {c['reason']}")
            lines.append(f"- **Before prompt:** {c['before_prompt']}")
            lines.append(f"- **After prompt:** {c['after_prompt']}")
            if c.get("before_clue") != c.get("after_clue"):
                lines.append(f"- **After target_clue:** `{c['after_clue']}`")
            lines.append(f"- **Before core_idea:** {c['before_core_idea']}")
            lines.append(f"- **After core_idea:** {c['after_core_idea']}")
            if c.get("before_coaching") != c.get("after_coaching"):
                lines.append(f"- **After coaching_guidance:** {c['after_coaching']}")
            tc_after = c.get("after_two_choices", {})
            opts = tc_after.get("options", [])
            ck = tc_after.get("correct_key", "?")
            if opts:
                lines.append(f"- **After A/B (correct={ck}):**")
                for o in opts:
                    lines.append(f"  - **{o.get('key')}:** {o.get('text')}")
            lines.append("")

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _parse_band_filter(raw: str) -> set[int]:
    bands: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            bands.update(range(int(lo), int(hi) + 1))
        else:
            bands.add(int(part))
    return bands


def discover_target_lessons(
    *,
    lessons_dir: Path = LESSONS_DIR,
    skills: list[str] | None = None,
    lesson_ids: list[str] | None = None,
    bands: set[int] | None = None,
    include_legacy: bool = False,
) -> list[Path]:
    """Select target lesson JSON files by explicit lesson_id or skill/band filters."""
    all_paths = sorted(lessons_dir.glob("*.json"))
    if lesson_ids:
        wanted = set(lesson_ids)
        return [p for p in all_paths if p.stem in wanted]

    skill_set = set(CANONICAL_SKILLS.keys()) if (not skills or "all" in skills) else set(skills)
    selected: list[Path] = []
    for path in all_paths:
        if not include_legacy and parse_rung_seq(path.stem) is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        if meta.get("skill") not in skill_set:
            continue
        if bands and int(meta.get("target_grade", 0)) not in bands:
            continue
        selected.append(path)
    return selected


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Selectively polish Guided Reading Coach v5 lessons by skill.")
    parser.add_argument(
        "--skill",
        action="append",
        choices=[*sorted(CANONICAL_SKILLS.keys()), "all"],
        default=[],
        help="Skill(s) to polish (repeatable; ignored when --lesson is specified)",
    )
    parser.add_argument("--lesson", action="append", default=[], help="Specific lesson_id(s) to polish (repeatable)")
    parser.add_argument("--bands", default="", help="Optional band filter, e.g. '8-12' or '6,8,10'")
    parser.add_argument("--include-legacy", action="store_true", help="Include legacy _0001/_demo lessons")
    parser.add_argument("--backend", default="openrouter", choices=["openrouter", "openai-compat", "gemini", "xai", "mock"])
    parser.add_argument("--model", default="", help="Model ID (defaults to env or provider default)")
    parser.add_argument("--base-url", default="", help="Optional custom OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="", help="Optional API key override")
    parser.add_argument("--out-dir", default="", help="Staging output directory (default: staging/<skill>_polish)")
    parser.add_argument("--concurrency", type=int, default=3, help="Parallel lesson workers")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true", help="Skip lessons already passing in manifest & staging")
    parser.add_argument("--dry-run", action="store_true", help="List matching lessons without calling any LLM")
    args = parser.parse_args()

    if not args.lesson and not args.skill:
        parser.error("Provide --skill <skill> (or --skill all) or at least one --lesson <lesson_id>.")

    band_set = _parse_band_filter(args.bands) if args.bands else None
    lesson_paths = discover_target_lessons(
        skills=args.skill,
        lesson_ids=args.lesson,
        bands=band_set,
        include_legacy=args.include_legacy,
    )
    if not lesson_paths:
        print("No matching lessons found.", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"Found {len(lesson_paths)} target lesson(s):")
        for p in lesson_paths:
            print(f"  - {p.stem}")
        return 0

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif len(args.skill) == 1 and args.skill[0] != "all" and not args.lesson:
        out_dir = STAGING_DIR / f"{args.skill[0]}_polish"
    else:
        out_dir = STAGING_DIR / "skill_polish"

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    existing_results: dict[str, dict[str, Any]] = {}
    if args.resume and manifest_path.is_file():
        try:
            for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
                if rec.get("ok") and (out_dir / f"{rec['lesson_id']}.json").is_file():
                    existing_results[rec["lesson_id"]] = rec
        except Exception:
            pass

    client = build_client(
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )

    to_run = [p for p in lesson_paths if p.stem not in existing_results]
    print(
        f"Polishing {len(to_run)} lesson(s) ({len(existing_results)} resumed) "
        f"via {args.backend}:{client.model} -> {out_dir}"
    )

    results_map: dict[str, dict[str, Any]] = dict(existing_results)
    if to_run:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {pool.submit(polish_one_lesson, p, client, out_dir): p for p in to_run}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    rec = {"lesson_id": p.stem, "ok": False, "errors": [str(exc)]}
                results_map[rec["lesson_id"]] = rec
                if rec.get("ok"):
                    print(
                        f"  [OK]   {rec['lesson_id']}: {rec['changed_count']}/5 rewritten "
                        f"({rec['changed_ids']}) [{rec['elapsed_ms']}ms]"
                    )
                else:
                    print(f"  [FAIL] {rec['lesson_id']}: {rec.get('errors')}")
                ordered_now = [results_map[k] for k in sorted(results_map)]
                manifest_path.write_text(json.dumps(ordered_now, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ordered = [results_map[k] for k in sorted(results_map)]
    manifest_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    title_label = (
        CANONICAL_SKILLS.get(args.skill[0], args.skill[0])
        if (len(args.skill) == 1 and args.skill[0] != "all" and not args.lesson)
        else "Multi-Skill"
    )
    report_path = write_report(ordered, out_dir, f"{args.backend}:{client.model}", title_label)
    ok_count = sum(1 for r in ordered if r.get("ok"))
    total_rewritten = sum(r.get("changed_count", 0) for r in ordered if r.get("ok"))
    print(f"\nDone: {ok_count}/{len(ordered)} valid, {total_rewritten} items rewritten. Report: {report_path}")
    return 0 if ok_count == len(ordered) else 1


if __name__ == "__main__":
    raise SystemExit(main())
