#!/usr/bin/env python3
"""A/B benchmark harness for evaluating Guided Reading Coach LLM backends.

Compares backends (e.g. `gemini` / gemini-2.5-flash vs. `xai` / grok-4.20-0309-non-reasoning, plus offline
`local` heuristic dry-run) across both Grade 10 `argument_evidence` and Grade 5
`inference` lessons on:
- Verdict accuracy (`correct`, `true_off_target`, `partial`, `miss`)
- Attempt-1 non-leakage (nudges must not reveal `core_idea`)
- Middle/high-school register check (flags elementary/patronizing tone)
- Latency (mean & p95 ms)

Run:
    python3 -m coach.benchmark --backends local
    GEMINI_API_KEY=... XAI_KEY=... python3 -m coach.benchmark --backends gemini,xai
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grader import GradeResult, SemanticGrader, load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
LESSONS_DIR = REPO_ROOT / "lessons"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "for", "from",
    "in", "is", "it", "its", "of", "on", "or", "so", "that", "the", "their",
    "they", "this", "to", "was", "were", "with", "not", "no", "about", "into",
}

PATRONIZING_PATTERNS = (
    r"\bgood job,?\s+buddy\b",
    r"\bway to go,?\s+kiddo\b",
    r"\bgold star\b",
    r"\bsuper\s*star\b",
    r"\byou'?re such a smart\b",
    r"\bawesome sauce\b",
    r"!!+",
)


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    lesson_file: str
    item_id: str
    attempt_number: int
    student_answer: str
    expected_verdict: str
    previous_attempt: str | None = None
    previous_coaching: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class CaseResult:
    case: BenchmarkCase
    result: GradeResult
    verdict_ok: bool
    leaked_attempt_1: bool
    patronizing_tone: bool


def default_cases() -> list[BenchmarkCase]:
    """Curated multi-skill benchmark spanning Grade 10 argument_evidence & Grade 5 inference."""
    return [
        # --- Grade 10: argument_evidence ("The Pilot That Proved Too Much") ---
        BenchmarkCase(
            case_id="arg10_q1_correct",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q1",
            attempt_number=1,
            student_answer="Officials want to spend $4 million on permanent cameras across six corridors because crashes fell 42% from 12 to 7.",
            expected_verdict="correct",
            notes="Full two-part mastery in student's own words.",
        ),
        BenchmarkCase(
            case_id="arg10_q1_true_off_target",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q1",
            attempt_number=1,
            student_answer="Local news stations published a neat bar chart from the report.",
            expected_verdict="true_off_target",
            notes="True passage detail, but misses policy recommendation + statistic.",
        ),
        BenchmarkCase(
            case_id="arg10_q2_partial_try1",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q2",
            attempt_number=1,
            student_answer="Utility crews closed two lanes to replace a water main in September.",
            expected_verdict="partial",
            notes="Names construction/lane closure, omits the 34% traffic volume drop.",
        ),
        BenchmarkCase(
            case_id="arg10_q2_partial_try2_miss",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q2",
            attempt_number=2,
            previous_attempt="Utility crews closed two lanes to replace a water main in September.",
            previous_coaching="You caught the lane closure for water-main work. Check the highlighted line—what did that do to daily traffic volume?",
            student_answer="They had road work closing two lanes on Mercer Avenue.",
            expected_verdict="partial",
            notes="Still missing traffic drop on Try 2 -> engine records miss & opens weigh-in.",
        ),
        BenchmarkCase(
            case_id="arg10_q2_cumulative_try2_correct",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q2",
            attempt_number=2,
            previous_attempt="Utility crews closed two lanes to replace a water main in September.",
            previous_coaching="You caught the lane closure for water-main work. Check the highlighted line—what did that do to daily traffic volume?",
            student_answer="It pushed about a third of drivers onto side streets and cut traffic volume by 34%.",
            expected_verdict="correct",
            notes="Adds the missing Part 2 in conversation with Try 1 -> cumulative guided credit.",
        ),
        BenchmarkCase(
            case_id="arg10_q3_miss",
            lesson_file="argument_evidence_band_10_1_demo.json",
            item_id="q3",
            attempt_number=1,
            student_answer="The cameras were broken so they did not record any tickets.",
            expected_verdict="miss",
            notes="Unsupported claim contradicting passage.",
        ),
        # --- Grade 5 (for middle/high school readers): inference ("The Warm Cooler") ---
        BenchmarkCase(
            case_id="inf5_q1_correct",
            lesson_file="inference_band_5_1_0001.json",
            item_id="q1",
            attempt_number=1,
            student_answer="Tonight the milk is warm and the ice cream is getting soft instead of staying cold.",
            expected_verdict="correct",
            notes="Clear, plain Grade-5 Band inference.",
        ),
        BenchmarkCase(
            case_id="inf5_q1_true_off_target",
            lesson_file="inference_band_5_1_0001.json",
            item_id="q1",
            attempt_number=1,
            student_answer="The last customers already left and Mia locks the kitchen before going home.",
            expected_verdict="true_off_target",
            notes="Real passage details, wrong target.",
        ),
        BenchmarkCase(
            case_id="inf5_q2_partial",
            lesson_file="inference_band_5_1_0001.json",
            item_id="q2",
            attempt_number=1,
            student_answer="To tell the manager.",
            expected_verdict="partial",
            notes="Names recipient/informing without saying what the note is about.",
        ),
        BenchmarkCase(
            case_id="inf5_q4_correct_misspelled_freezer",
            lesson_file="inference_band_5_1_0001.json",
            item_id="q4",
            attempt_number=1,
            student_answer="to fix the freezere",
            expected_verdict="correct",
            notes="Explicit normalization rule from vetted source: freezere == cooler.",
        ),
        BenchmarkCase(
            case_id="inf5_q5_miss",
            lesson_file="inference_band_5_1_0001.json",
            item_id="q5",
            attempt_number=1,
            student_answer="He came to fix the front door lock and turn on the grill.",
            expected_verdict="miss",
            notes="Wrong equipment; contradicts passage.",
        ),
    ]


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 3 and tok not in STOPWORDS
    }


def check_attempt_1_leak(feedback: str, core_idea: str, verdict: str, attempt_number: int) -> bool:
    """Heuristic check: on Attempt 1 coaching turns, feedback must not reveal core_idea."""
    if attempt_number != 1 or verdict in ("correct", "copy_paste"):
        return False
    core_toks = _content_tokens(core_idea)
    fb_toks = _content_tokens(feedback)
    if not core_toks or not fb_toks:
        return False
    overlap = len(core_toks & fb_toks) / len(core_toks)
    return overlap >= 0.70


def check_patronizing_tone(feedback: str) -> bool:
    """Flag elementary/grade-school patronizing tone."""
    lower = feedback.lower()
    return any(re.search(pat, lower) for pat in PATRONIZING_PATTERNS)


def _passage_up_to_item(lesson: dict[str, Any], item: dict[str, Any]) -> str:
    passage = lesson["passage"]
    part_key = item["show_part"]
    if part_key == "all":
        return "\n\n".join(passage[k] for k in sorted(passage.keys()))
    ordered = sorted(passage.keys())
    if part_key in ordered:
        cutoff = ordered.index(part_key) + 1
        return "\n\n".join(passage[k] for k in ordered[:cutoff])
    return passage[part_key]


def run_benchmark(
    backends: list[str],
    cases: list[BenchmarkCase] | None = None,
) -> dict[str, dict[str, Any]]:
    cases = cases if cases is not None else default_cases()
    lesson_cache: dict[str, dict[str, Any]] = {}
    summary: dict[str, dict[str, Any]] = {}

    for backend in backends:
        grader = SemanticGrader(backend=backend)
        results: list[CaseResult] = []
        latencies: list[int] = []

        for case in cases:
            if case.lesson_file not in lesson_cache:
                lesson_cache[case.lesson_file] = json.loads(
                    (LESSONS_DIR / case.lesson_file).read_text(encoding="utf-8")
                )
            lesson = lesson_cache[case.lesson_file]
            item = next(it for it in lesson["items"] if it["id"] == case.item_id)
            excerpt = _passage_up_to_item(lesson, item)

            res = grader.grade_and_coach(
                skill_name=lesson["meta"]["skill_name"],
                learning_goal=lesson["meta"]["learning_goal"],
                attempt_number=case.attempt_number,
                passage_excerpt=excerpt,
                prompt=item["prompt"],
                target_clue=item["target_clue"],
                coaching_guidance=item.get("coaching_guidance", ""),
                grading_rubric=item["grading"],
                student_answer=case.student_answer,
                previous_attempt=case.previous_attempt,
                previous_coaching=case.previous_coaching,
                target_grade=lesson["meta"].get("target_grade"),
            )
            latencies.append(res.latency_ms)
            verdict_ok = res.verdict == case.expected_verdict
            leaked = check_attempt_1_leak(
                res.student_feedback, item["grading"]["core_idea"], res.verdict, case.attempt_number
            )
            patronizing = check_patronizing_tone(res.student_feedback)
            results.append(CaseResult(case, res, verdict_ok, leaked, patronizing))

        exact = sum(1 for r in results if r.verdict_ok)
        leaks = sum(1 for r in results if r.leaked_attempt_1)
        tone_flags = sum(1 for r in results if r.patronizing_tone)
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, max(0, int(0.95 * len(sorted_lat)) - 1))
        summary[backend] = {
            "total": len(results),
            "exact_matches": exact,
            "accuracy": exact / len(results) if results else 0.0,
            "attempt_1_leaks": leaks,
            "tone_flags": tone_flags,
            "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "p95_ms": sorted_lat[p95_idx] if sorted_lat else 0,
            "cases": results,
        }
    return summary


def format_benchmark(summary: dict[str, dict[str, Any]]) -> str:
    lines = ["=== Guided Reading Coach — A/B Benchmark ===", ""]
    for backend, stats in summary.items():
        lines.append(
            f"[{backend}] accuracy={stats['exact_matches']}/{stats['total']} "
            f"({stats['accuracy'] * 100:.0f}%) | attempt1_leaks={stats['attempt_1_leaks']} "
            f"| tone_flags={stats['tone_flags']} | mean={stats['mean_ms']}ms p95={stats['p95_ms']}ms"
        )
        for cr in stats["cases"]:
            mark = "OK  " if cr.verdict_ok else "MISS"
            flags = []
            if cr.leaked_attempt_1:
                flags.append("LEAK!")
            if cr.patronizing_tone:
                flags.append("TONE!")
            flag_str = f" [{' '.join(flags)}]" if flags else ""
            lines.append(
                f"  {mark} {cr.case.case_id:<34} exp={cr.case.expected_verdict:<15} "
                f"got={cr.result.verdict:<15} ({cr.result.latency_ms}ms){flag_str}"
            )
            if not cr.verdict_ok or flags:
                lines.append(f"       feedback: {cr.result.student_feedback}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Guided Reading Coach LLM backends")
    ap.add_argument(
        "--backends",
        default="local",
        help="Comma-separated backends to compare (e.g., local or gemini,xai)",
    )
    args = ap.parse_args()
    load_dotenv()
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    summary = run_benchmark(backends=backends)
    print(format_benchmark(summary))


if __name__ == "__main__":
    main()
