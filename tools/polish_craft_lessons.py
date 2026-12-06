#!/usr/bin/env python3
"""Provider-agnostic selective polish tool for craft_and_perspective v5 lessons.

Audits craft_and_perspective lessons and rewrites ONLY unanchored "guess-the-rubric-tone/effect"
items (plus any items with inaccurate coaching guidance) so that:
  1. The prompt anchors the target tone/effect/perspective and asks HOW the author's craft creates it.
  2. All coupled fields (watch_for, coaching_guidance, grading, two_choices) are updated together
     so the rubric evaluates the craft mechanism rather than parroting an effect word already in
     the prompt, and two_choices stays non-trivial and balanced.
  3. Already-anchored items stay byte-for-byte identical.
  4. lesson["passage"] and lesson["meta"] stay byte-for-byte identical.
  5. Every output passes validate_v5_lesson(..., strict_length=True, strict_quality=True).

Outputs go to staging/craft_polish/ along with a Markdown before/after REPORT.md so you can
review every change before promoting into lessons/.

Examples:
  # Dry run (no API calls) to list target lessons
  python3 tools/polish_craft_lessons.py --dry-run

  # Run via OpenRouter (uses OPENROUTER_API_KEY from .env) with Gemini 2.5 Pro
  python3 tools/polish_craft_lessons.py --backend openrouter --model google/gemini-2.5-pro --resume

  # Run against a single lesson first to inspect quality
  python3 tools/polish_craft_lessons.py --backend openrouter --model google/gemini-2.5-pro \\
      --lesson craft_and_perspective_band_7_2_0109

  # Run against a Runpod vLLM pod
  python3 tools/polish_craft_lessons.py --backend openai-compat \\
      --base-url https://<pod-id>-8000.proxy.runpod.net/v1 \\
      --model openai/gpt-oss-120b --resume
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

from coach.grader import load_dotenv
from coach.schema import validate_v5_lesson
from tools.lesson_factory import (
    LLMClient,
    _ensure_mixed_two_choices_keys,
    _sanitize_item_typography,
    _tidy_verbatim_clues,
)

LESSONS_DIR = REPO_ROOT / "lessons"
DEFAULT_OUT_DIR = REPO_ROOT / "staging" / "craft_polish"

POLISH_SYSTEM_PROMPT = """You are a senior middle/high-school ELA curriculum editor polishing existing Guided Reading Coach v5 lessons for the skill `craft_and_perspective` (Author's Craft, Character & Perspective).

YOUR GOAL (SELECTIVE, SURGICAL POLISH):
Fix the "guess-the-rubric-adjective" flaw in Author's Craft questions while leaving already-strong items untouched.

WHEN AN ITEM MUST BE REWRITTEN:
1. UNANCHORED TONE / EFFECT / FUNCTION STEM:
   - The prompt asks an open-ended question like "What does X reveal about his tone?", "What effect does X have?", "How does X contribute to the overall tone?", "What impression does X create?", or "How does X function as a narrative strategy?" where a thoughtful student reading ONLY up to `show_part` could legitimately infer a different tone/effect (e.g., reading a line as "ominous" or "vivid" instead of "humorous" or "mocking"), YET the rubric (`core_idea` / `accept_ideas`) only accepts ONE narrow tone/effect label.
   - FIX: Anchor the prompt to the target tone, effect, perspective, or contrast — naming it clearly in the stem — and ask HOW the author's specific craft choice (word choice, contrast, imagery, exaggeration, repetition, dialogue, structure, point of view) creates that effect.
   - Example:
     * BEFORE (unanchored): "What does the narrator's remark about planning a three-month trip but staying six or seven years reveal about his tone?"
     * AFTER (anchored): "How does the narrator's contrast between his 'three-month pleasure excursion' and 'six or seven uncommonly long years' create a wry, ironic tone?"
2. INACCURATE OR LEAKY COACHING / EXCERPT VIOLATION:
   - `coaching_guidance` misdescribes the actual text (e.g., calling an exclamation-marked sentence "flat, matter-of-fact"), leaks `core_idea` into `watch_for`, or relies on a tone/fact that only appears in a LATER part beyond `show_part`.

WHEN AN ITEM MUST BE LEFT UNCHANGED:
- Already anchored to the target effect/tone/mechanism (e.g., "How does Twain's description of the steamboat's progress create a comedic effect?", "How do Crane's metaphors and dialogue create a sense of collective peril?").
- Clear, text-grounded character/craft/evidence questions where the prompt unambiguously matches what the rubric expects (no "guess my tone word" trap) and the coaching guidance is accurate.

CRITICAL COUPLED-FIELD RULES FOR EVERY REWRITTEN ITEM:
When you rewrite an item, you MUST update ALL coupled fields together as one coherent unit:
1. Keep `id`, `type` ("short_answer"), and `show_part` identical to the original item.
2. Keep `target_clue` copied **character-for-character verbatim** from the passage text up to `show_part` (you may join two verbatim excerpts with ` ... `). Never modify the passage itself.
3. Vary question stems across Q1-Q5 so the lesson reads like a skilled human teacher, never repetitive boilerplate.
4. Calibrate sentence clarity to `meta.target_grade` while maintaining a respectful middle/high-school register (Grades 6-12; never babyish).
5. `watch_for` (Reading Tip): Direct the student's attention to the relevant detail/contrast WITHOUT stating or summarizing `core_idea`.
6. `coaching_guidance`: Accurately describe the actual wording/punctuation in `target_clue` and how a coach should guide the student toward the craft mechanism.
7. `grading.core_idea` & `grading.accept_ideas` (2-3 varied student paraphrases): Focus credit on **HOW the craft choice creates the anchored effect** (the textual contrast, word choice, imagery, irony, or structural move) — NOT merely repeating the tone/effect label already stated in the prompt!
8. `grading.key_concepts`: 1-2 groups (at least 2 if `require_both_parts: true`). Put concise 1-2 word student concept stems drawn from `core_idea` and `accept_ideas` (NOT long passage quotes) so `core_idea` and paraphrases match cleanly while the wrong `two_choices` option does NOT match as correct. Avoid putting generic words from the prompt or from the wrong distractor into `terms`.
9. `grading.true_off_target_examples` (at least 1 real detail from that part of the passage that is true yet doesn't answer the question) and `grading.not_required` (1-2 full-phrase details).
10. `grading.confirm` & `grading.miss_explanation`: Concise, accurate, aligned to the rewritten stem and mechanism.
11. `two_choices`:
    - Must test the **craft mechanism / reading** rather than repeating an effect label already given away in the prompt!
    - Keep Option A and Option B roughly balanced in length (within 1.8x word count, strictly <= 2.2x).
    - Make the wrong option a genuinely plausible misreading grounded in the passage — never cartoonish or absurd.
    - Preserve `correct_key` ("A" or "B") so the lesson as a whole keeps a mix of A and B across Q1-Q5.
12. Use standard ASCII hyphens (`-`) and ordinary spaces in item text (never Unicode non-breaking hyphens or narrow no-break spaces).

OUTPUT CONTRACT:
Return ONLY valid JSON with these exact top-level keys:
{
  "changes": [
    {
      "id": "q1",
      "reason": "<1 concise sentence explaining why this item needed rewriting>",
      "item": { ... full replacement v5 short_answer item object ... }
    }
  ],
  "unchanged": [
    {
      "id": "q2",
      "reason": "<brief note why this item is already well-anchored>"
    }
  ]
}
If NO items in the lesson need changes, return `"changes": []` and list all 5 ids in `"unchanged"`.
"""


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
    """Splice model-provided item rewrites into a deep copy, leaving untouched items byte-identical."""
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
        # Lock structural identity fields
        cleaned["id"] = orig_item["id"]
        cleaned["type"] = "short_answer"
        cleaned["show_part"] = orig_item["show_part"]

        updated["items"][by_id[item_id]] = cleaned
        applied_records.append(
            {
                "id": item_id,
                "reason": reason,
                "before_prompt": orig_item.get("prompt", ""),
                "after_prompt": cleaned.get("prompt", ""),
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
    t0 = time.perf_counter()

    user_payload = {
        "task": "Audit all 5 items in this craft_and_perspective lesson and return ONLY the items that need anchoring or coaching/rubric repair.",
        "lesson_id": lesson_id,
        "meta": original["meta"],
        "passage": original["passage"],
        "items": original["items"],
    }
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
                "task": "Your previous JSON rewrite failed strict v5 validation. Fix ONLY the validation errors below while preserving the anchored craft stems and coupled-field alignment.",
                "validation_errors": last_errors,
                "original_lesson": user_payload,
                "previous_candidate_items": updated["items"] if updated else original["items"],
            }
            prompt_to_send = json.dumps(repair_payload, indent=2, ensure_ascii=False)

        resp = client.call_json(POLISH_SYSTEM_PROMPT, prompt_to_send)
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
        "band": original["meta"].get("band_label", ""),
        "title": original["meta"].get("title", ""),
        "ok": True,
        "changed_count": len(applied),
        "changed_ids": [r["id"] for r in applied],
        "applied": applied,
        "unchanged": unchanged_notes,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "elapsed_ms": elapsed_ms,
    }


def write_report(results: list[dict[str, Any]], out_dir: Path, model_label: str) -> Path:
    lines: list[str] = [
        "# Craft & Perspective Polish Report",
        "",
        f"- **Model:** `{model_label}`",
        f"- **Lessons processed:** {len(results)}",
        f"- **Passed strict v5 validation:** {sum(1 for r in results if r.get('ok'))}/{len(results)}",
        f"- **Total items rewritten:** {sum(r.get('changed_count', 0) for r in results if r.get('ok'))}",
        f"- **Total tokens:** {sum(r.get('tokens_in', 0) for r in results):,} in / {sum(r.get('tokens_out', 0) for r in results):,} out",
        "",
    ]

    for r in sorted(results, key=lambda x: x["lesson_id"]):
        lid = r["lesson_id"]
        if not r.get("ok"):
            lines.append(f"## ❌ `{lid}` — FAILED")
            for err in r.get("errors", []):
                lines.append(f"- {err}")
            lines.append("")
            continue

        changed = r.get("applied", [])
        header = f"## `{lid}` ({r.get('band', '')}) — {r.get('title', '')} [{len(changed)}/5 rewritten]"
        lines.append(header)
        if not changed:
            lines.append("_All 5 items left unchanged._")
            lines.append("")
            continue

        for c in changed:
            lines.append(f"### `{c['id']}` — {c['reason']}")
            lines.append(f"- **Before prompt:** {c['before_prompt']}")
            lines.append(f"- **After prompt:** {c['after_prompt']}")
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


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Selectively polish craft_and_perspective lessons.")
    parser.add_argument("--backend", default="openrouter", choices=["openrouter", "openai-compat", "gemini", "xai"])
    parser.add_argument("--model", default="google/gemini-4-hydrogen", help="Model ID (default: google/gemini-4-hydrogen)")
    parser.add_argument("--base-url", default="", help="Optional custom OpenAI-compatible base URL (e.g., Runpod vLLM)")
    parser.add_argument("--api-key", default="", help="Optional API key override")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Staging output directory")
    parser.add_argument("--lesson", action="append", default=[], help="Filter to specific lesson_id(s)")
    parser.add_argument("--concurrency", type=int, default=3, help="Parallel lesson workers")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true", help="Skip lessons already present in manifest & staging")
    parser.add_argument("--dry-run", action="store_true", help="List matching lessons without calling any LLM")
    args = parser.parse_args()

    lesson_paths = sorted(LESSONS_DIR.glob("craft_and_perspective_*.json"))
    if args.lesson:
        wanted = set(args.lesson)
        lesson_paths = [p for p in lesson_paths if p.stem in wanted]
    if not lesson_paths:
        print("No matching craft_and_perspective lessons found.", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"Found {len(lesson_paths)} craft_and_perspective lessons:")
        for p in lesson_paths:
            print(f"  - {p.stem}")
        return 0

    out_dir = Path(args.out_dir)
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
        f"Polishing {len(to_run)} lessons ({len(existing_results)} resumed) "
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
                # Persist incremental manifest so --resume always recovers cleanly
                ordered_now = [results_map[k] for k in sorted(results_map)]
                manifest_path.write_text(json.dumps(ordered_now, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ordered = [results_map[k] for k in sorted(results_map)]
    manifest_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path = write_report(ordered, out_dir, f"{args.backend}:{client.model}")
    ok_count = sum(1 for r in ordered if r.get("ok"))
    total_rewritten = sum(r.get("changed_count", 0) for r in ordered if r.get("ok"))
    print(f"\nDone: {ok_count}/{len(ordered)} valid, {total_rewritten} items rewritten. Report: {report_path}")
    return 0 if ok_count == len(ordered) else 1


if __name__ == "__main__":
    raise SystemExit(main())
