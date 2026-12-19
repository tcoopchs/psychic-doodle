#!/usr/bin/env python3
"""Instant $0 tests for LearnLM PARTS grader tuning, A/B benchmark, and multi-skill v5 lessons.

Run:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.benchmark import (
    check_attempt_1_leak,
    check_patronizing_tone,
    format_benchmark,
    run_benchmark,
)
from coach.engine import LessonEngine, TokenSigner, is_refusal
from coach.grader import (
    ATTEMPT_2_ADDENDUM,
    GEMINI_RESPONSE_SCHEMA,
    HARD_MAX_OUTPUT_TOKENS,
    SYSTEM_PROMPT,
    VALID_VERDICTS,
    SemanticGrader,
    _sanitize_attempt_2_miss_feedback,
    build_grading_payload,
    get_max_output_tokens,
    load_dotenv,
    system_prompt_for_attempt,
)
from coach.progression import LessonOutcome, evaluate_progression
from coach.schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    validate_v5_lesson,
)

LESSONS_DIR = REPO_ROOT / "lessons"
INFERENCE_LESSON_PATH = LESSONS_DIR / "inference_band_5_1_0001.json"


class TestLearnLMGraderConfig(unittest.TestCase):
    def test_parts_framing_and_middle_high_school_guardrail(self):
        for section in ("# Persona", "# Audience", "# Restrictions", "# Task", "# Style"):
            self.assertIn(section, SYSTEM_PROMPT)
        lower = SYSTEM_PROMPT.lower()
        self.assertIn("middle-school and high-school", lower)
        self.assertIn("elementary/grade-school", lower)
        self.assertIn("target_grade", SYSTEM_PROMPT)
        self.assertIn("previous_attempt", SYSTEM_PROMPT)
        self.assertIn("previous_coaching", SYSTEM_PROMPT)
        # Attempt 2 must not spoil the A/B weigh-in, and internal "target clue" jargon must never leak
        self.assertIn("do not spoil the a/b answer", lower)
        self.assertIn("without ever saying \"target clue\"", lower)
        # Multi-part Try-1 guardrail (prevents narrowing nudge to 1 half when both parts are required)
        self.assertIn("prompt for both required parts", lower)
        # Plain-English comprehension & cumulative-credit fairness guardrails
        self.assertIn("never revoke credit", lower)
        self.assertIn("judge comprehension, not formal vocabulary", lower)
        # Stage-specific system prompt adds ATTEMPT_2_ADDENDUM only on attempt >= 2
        self.assertEqual(system_prompt_for_attempt(1), SYSTEM_PROMPT)
        self.assertIn(ATTEMPT_2_ADDENDUM, system_prompt_for_attempt(2))
        self.assertIn("CUMULATIVE CREDIT FIRST", ATTEMPT_2_ADDENDUM)

    def test_attempt_2_miss_payload_and_post_guard_prevent_try1_drift(self):
        p1 = build_grading_payload(
            skill_name="Evaluating Claims & Evidence",
            learning_goal="Evaluate claims.",
            attempt_number=1,
            passage_excerpt="Sample text.",
            prompt="Why?",
            target_clue="Sample text.",
            coaching_guidance="",
            grading_rubric={"core_idea": "Because X."},
            student_answer="Guess.",
        )
        p2 = build_grading_payload(
            skill_name="Evaluating Claims & Evidence",
            learning_goal="Evaluate claims.",
            attempt_number=2,
            passage_excerpt="Sample text.",
            prompt="Why?",
            target_clue="Sample text.",
            coaching_guidance="",
            grading_rubric={"core_idea": "Because X."},
            student_answer="Still guessing.",
            previous_attempt="Guess.",
            previous_coaching="Look again at the highlighted line below: why did X happen?",
        )
        self.assertEqual(p1["turn_mode"], "ATTEMPT_1_OPEN_COACHING")
        self.assertEqual(p2["turn_mode"], "ATTEMPT_2_FINAL_BEFORE_TWO_CHOICE")

        rubric = {"core_idea": "Because X.", "confirm": "Right."}
        # Real drifted output observed in pilot testing: keep gap diagnosis, strip Try-1 question & highlighted-line directive
        drifted = (
            "This still counts as a miss because your answers describe what soft and hard boundaries are, "
            "but they don't explain why researchers needed to test both kinds. "
            "Look at the highlighted line with the barbecue example: what would researchers learn?"
        )
        cleaned = _sanitize_attempt_2_miss_feedback(drifted, "partial", 2, rubric)
        self.assertIn("still counts as a miss", cleaned.lower())
        self.assertNotIn("?", cleaned)
        self.assertNotIn("highlighted line", cleaned.lower())
        self.assertIn("two choices below", cleaned.lower())

        # Try-1 coaching and Try-2 correct feedback must remain untouched
        try1_msg = "Look at the highlighted line below: what downside do they point out?"
        self.assertEqual(_sanitize_attempt_2_miss_feedback(try1_msg, "miss", 1, rubric), try1_msg)
        try2_ok = "You nailed it — nice connection!"
        self.assertEqual(_sanitize_attempt_2_miss_feedback(try2_ok, "correct", 2, rubric), try2_ok)

        # Verify SemanticGrader sends ATTEMPT_2_ADDENDUM and sanitizes mocked OpenRouter Try-2 miss
        captured_bodies: list[dict] = []

        def fake_post(url, headers, body, timeout):
            captured_bodies.append(body)
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "reason": "Missing part 2.",
                            "verdict": "partial",
                            "student_feedback": (
                                "You identified part 1, but your answer still misses part 2. "
                                "Look again at the highlighted line below and explain part 2?"
                            ),
                        })
                    }
                }]
            }

        prev_key = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "test-key"
        try:
            grader = SemanticGrader("openrouter", http_post=fake_post)
            res = grader.grade_and_coach(
                skill_name="Evaluating Claims & Evidence",
                learning_goal="Evaluate claims.",
                attempt_number=2,
                passage_excerpt="Sample text.",
                prompt="Why?",
                target_clue="Sample text.",
                coaching_guidance="",
                grading_rubric=rubric,
                student_answer="Only part 1.",
                previous_attempt="Off target.",
                previous_coaching="Look at the highlighted line below: what is part 1?",
            )
            self.assertEqual(len(captured_bodies), 1)
            sys_msg = captured_bodies[0]["messages"][0]["content"]
            self.assertIn("ACTIVE TURN OVERRIDE: ATTEMPT 2 OF 2", sys_msg)
            self.assertNotIn("?", res.student_feedback)
            self.assertNotIn("highlighted line", res.student_feedback.lower())
            self.assertIn("two choices below", res.student_feedback.lower())
        finally:
            if prev_key is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = prev_key

    def test_refusal_variants_handled_deterministically(self):
        for phrase in ("idk", "idn", "dunno", "no idea", "i have no idea", "not sure", "i'm not sure", "im not sure"):
            self.assertTrue(is_refusal(phrase), f"Expected {phrase!r} to be treated as refusal")
        self.assertFalse(is_refusal("I am not sure whether it means shade or moisture, maybe shade"))

    def test_gemini_schema_orders_reason_before_verdict_and_feedback(self):
        self.assertEqual(
            GEMINI_RESPONSE_SCHEMA["propertyOrdering"],
            ["reason", "verdict", "student_feedback"],
        )
        self.assertEqual(
            GEMINI_RESPONSE_SCHEMA["required"],
            ["reason", "verdict", "student_feedback"],
        )
        self.assertIn("side_question", VALID_VERDICTS)
        self.assertIn("off_task", VALID_VERDICTS)
        self.assertIn("prompt-injection", SYSTEM_PROMPT.lower())
        # Verify strict output token cap is bounded even if env var is set huge
        prev = os.environ.get("GRADER_MAX_TOKENS")
        try:
            os.environ["GRADER_MAX_TOKENS"] = "2000000"
            self.assertEqual(get_max_output_tokens(), HARD_MAX_OUTPUT_TOKENS)
            os.environ["GRADER_MAX_TOKENS"] = "350"
            self.assertEqual(get_max_output_tokens(), 350)
        finally:
            if prev is None:
                os.environ.pop("GRADER_MAX_TOKENS", None)
            else:
                os.environ["GRADER_MAX_TOKENS"] = prev

    def test_target_grade_passed_internally_never_student_facing(self):
        payload = build_grading_payload(
            skill_name="Making Inferences",
            learning_goal="Connect facts.",
            attempt_number=1,
            passage_excerpt="The milk is warm.",
            prompt="What changed?",
            target_clue="The milk is warm.",
            coaching_guidance="",
            grading_rubric={"core_idea": "The food is warm."},
            student_answer="The milk got warm.",
            target_grade=5,
        )
        self.assertEqual(payload["target_grade"], 5)

        # Engine passes target_grade into grader_payload, NOT into student-facing lesson_meta
        signer = TokenSigner(secret="grade-secret")
        engine = LessonEngine.from_file(INFERENCE_LESSON_PATH, SemanticGrader("local"), signer)
        r = engine.start()
        self.assertNotIn("target_grade", r["lesson_meta"])
        r = engine.step(r["state_token"], "read")
        r = engine.step(r["state_token"], "The milk is warm and the ice cream is soft.")
        self.assertEqual(r["inspector"]["grader_payload"]["target_grade"], 5)

    def test_load_dotenv_sets_missing_vars_without_overriding_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                "TEST_COACH_NEW_VAR=from_dotenv\n"
                "export TEST_COACH_QUOTED='quoted_val'\n"
                "TEST_COACH_EXISTING=from_dotenv\n",
                encoding="utf-8",
            )
            os.environ["TEST_COACH_EXISTING"] = "from_shell"
            os.environ.pop("TEST_COACH_NEW_VAR", None)
            os.environ.pop("TEST_COACH_QUOTED", None)
            try:
                load_dotenv(env_file)
                self.assertEqual(os.environ.get("TEST_COACH_NEW_VAR"), "from_dotenv")
                self.assertEqual(os.environ.get("TEST_COACH_QUOTED"), "quoted_val")
                self.assertEqual(os.environ.get("TEST_COACH_EXISTING"), "from_shell")
            finally:
                for k in ("TEST_COACH_NEW_VAR", "TEST_COACH_QUOTED", "TEST_COACH_EXISTING"):
                    os.environ.pop(k, None)


class TestInferenceLessonConversion(unittest.TestCase):
    def setUp(self):
        self.lesson = json.loads(INFERENCE_LESSON_PATH.read_text(encoding="utf-8"))

    def test_v5_schema_complete_and_no_dead_v3_fields(self):
        self.assertEqual(self.lesson["schema_version"], 5)
        self.assertEqual(self.lesson["lesson_id"], "inference_band_5_1_0001")
        self.assertEqual(self.lesson["meta"]["skill"], "inference")
        self.assertEqual(self.lesson["meta"]["target_grade"], 5)
        self.assertIn("skill_guide", self.lesson)
        self.assertEqual(len(self.lesson["items"]), 5)
        for dead_top in ("tutoring_instructions", "server_routes", "advance", "retry", "stopped"):
            self.assertNotIn(dead_top, self.lesson)
        for item in self.lesson["items"]:
            self.assertTrue(item.get("watch_for"))
            self.assertTrue(item.get("target_clue"))
            self.assertTrue(item.get("coaching_guidance"))
            self.assertNotIn("tutor_only", item)
            for dead in ("help", "if_they_say", "tell", "say_back"):
                self.assertNotIn(dead, item["grading"])
            tc = item["two_choices"]
            self.assertEqual([o["key"] for o in tc["options"]], ["A", "B"])
            self.assertIn(tc["correct_key"], ("A", "B"))

    def test_every_target_clue_is_verbatim_substring_of_passage(self):
        passage = self.lesson["passage"]
        for item in self.lesson["items"]:
            part_text = passage[item["show_part"]]
            self.assertIn(
                item["target_clue"],
                part_text,
                f"{item['id']} target_clue is not a verbatim substring of {item['show_part']}",
            )

    def test_end_to_end_inference_lesson_flow_and_cross_part_context(self):
        signer = TokenSigner(secret="inf-secret")
        engine = LessonEngine.from_file(INFERENCE_LESSON_PATH, SemanticGrader("local"), signer)

        r = engine.start()
        r = engine.step(r["state_token"], "read")
        self.assertEqual(r["phase"], "ATTEMPT_1")

        # Q1: true_off_target -> coached Try 2 -> guided ('g')
        r = engine.step(r["state_token"], "The last customers are gone and Mia locks the kitchen.")
        self.assertEqual(r["phase"], "ATTEMPT_2")
        self.assertEqual(r["inspector"]["verdict"], "true_off_target")
        r = engine.step(r["state_token"], "Tonight the milk is warm and the ice cream is soft.")
        self.assertEqual(r["inspector"]["counts"]["g"], 1)
        self.assertEqual(r["inspector"]["counts"]["anchor"], "g")

        # Q2: partial ("to tell the manager") -> Try 2 -> guided ('g')
        r = engine.step(r["state_token"], "To tell the manager.")
        self.assertEqual(r["phase"], "ATTEMPT_2")
        self.assertEqual(r["inspector"]["verdict"], "partial")
        r = engine.step(r["state_token"], "To tell the manager that the food in the cooler is warm.")
        self.assertEqual(r["inspector"]["counts"]["g"], 2)

        # Q3: Part 2 revealed; verify grader receives Part 1 + Part 2 combined (cross-part inference!)
        r = engine.step(r["state_token"], "She keeps the diner closed because the food is warm and unsafe to serve.")
        excerpt = r["inspector"]["grader_payload"]["passage_excerpt"]
        self.assertIn("The milk is warm in her hand.", excerpt)
        self.assertIn("She keeps the front door locked.", excerpt)
        self.assertEqual(r["inspector"]["counts"]["u"], 1)

        # Q4: Vetted source normalization rule — "to fix the freezere" is a full correct answer!
        r = engine.step(r["state_token"], "to fix the freezere")
        self.assertEqual(r["inspector"]["counts"]["u"], 2)

        # Q5: Full answer -> DONE + valid v5 ticket into progression engine
        r = engine.step(r["state_token"], "He opens the same cooler where Mia found the warm food.")
        self.assertEqual(r["phase"], "DONE")
        fields = signer.verify_ticket(r["ticket"])
        self.assertEqual(fields["version"], "v5")
        self.assertEqual(fields["from"], "inference_band_5_1_0001")
        self.assertEqual(fields["an"], "g")
        self.assertEqual(fields["items"], "gguuu")

        prog = evaluate_progression(LessonOutcome.from_ticket_fields(fields), current_band=5)
        self.assertEqual(prog.bucket, "m")  # 3u + 2g -> productive ZPD stay, never penalized!


class TestBenchmarkHarness(unittest.TestCase):
    def test_leak_and_patronizing_tone_detectors(self):
        self.assertTrue(
            check_attempt_1_leak(
                "The cooler is not keeping food cold so it needs repair.",
                "The cooler is not keeping food cold, so it needs repair.",
                "miss",
                1,
            )
        )
        self.assertFalse(
            check_attempt_1_leak(
                "Check the last line in paragraph 2—what stopped doing its job overnight?",
                "The cooler is not keeping food cold, so it needs repair.",
                "miss",
                1,
            )
        )
        self.assertTrue(check_patronizing_tone("Good job, buddy! You earned a gold star!"))
        self.assertFalse(check_patronizing_tone("Solid catch. Look back at that line about the cooler."))

    def test_offline_local_benchmark_dry_run(self):
        summary = run_benchmark(backends=["local"])
        self.assertIn("local", summary)
        stats = summary["local"]
        self.assertEqual(stats["total"], 11)
        self.assertEqual(stats["exact_matches"], 11)
        self.assertEqual(stats["attempt_1_leaks"], 0)
        self.assertEqual(stats["tone_flags"], 0)
        rendered = format_benchmark(summary)
        self.assertIn("arg10_q1_correct", rendered)
        self.assertIn("arg10_q2_cumulative_try2_correct", rendered)
        self.assertIn("inf5_q4_correct_misspelled_freezer", rendered)


class TestSixSkillCatalogAndLengthSpec(unittest.TestCase):
    def test_all_six_canonical_skills_present_and_valid_v5(self):
        lesson_files = sorted(LESSONS_DIR.glob("*.json"))
        self.assertGreaterEqual(len(lesson_files), 6)
        found_skills: set[str] = set()
        for path in lesson_files:
            lesson = json.loads(path.read_text(encoding="utf-8"))
            report = validate_v5_lesson(lesson, strict_length=True)
            self.assertTrue(report.ok, f"{path.name} failed v5 validation: {report.errors}")
            found_skills.add(lesson["meta"]["skill"])
        self.assertEqual(found_skills, set(CANONICAL_SKILLS.keys()))

    def test_no_scraping_artifacts_in_catalog_lessons(self):
        import re

        empty_brackets = re.compile(r"\[\s*[,;–-]*\s*\]")
        empty_parens = re.compile(r"\(\s*[,;–-]*\s*\)")
        ligatures = re.compile(r"[\ufb00-\ufb06]")
        space_before_punct = re.compile(r"(?<!\.)\s+[,;:?!]")
        for path in sorted(LESSONS_DIR.glob("*.json")):
            lesson = json.loads(path.read_text(encoding="utf-8"))
            texts = [(f"passage.{k}", v) for k, v in lesson.get("passage", {}).items() if isinstance(v, str)]
            for idx, item in enumerate(lesson.get("items", []), 1):
                for fld in ("prompt", "target_clue", "watch_for"):
                    val = item.get(fld)
                    if isinstance(val, str):
                        texts.append((f"item{idx}.{fld}", val))
            for loc, txt in texts:
                self.assertIsNone(empty_brackets.search(txt), f"{path.name} {loc}: empty brackets")
                self.assertIsNone(empty_parens.search(txt), f"{path.name} {loc}: empty parens")
                self.assertIsNone(ligatures.search(txt), f"{path.name} {loc}: unicode ligature")
                self.assertIsNone(space_before_punct.search(txt), f"{path.name} {loc}: stray space before punctuation")

    def test_in_range_band_lengths_for_matching_lessons(self):
        for fname in (
            "vocab_band_4_1_0001.json",
            "main_idea_band_4_1_0001.json",
            "craft_and_perspective_band_12_1_0001.json",
        ):
            lesson = json.loads((LESSONS_DIR / fname).read_text(encoding="utf-8"))
            report = validate_v5_lesson(lesson, strict_length=True)
            self.assertEqual(report.length_status, "in_range", f"{fname}: {report}")
            self.assertEqual(report.warnings, ())

    def test_strict_length_rejects_short_future_lesson_without_exception(self):
        lesson = json.loads((LESSONS_DIR / "text_structure_band_10_1_0001.json").read_text(encoding="utf-8"))
        lesson["meta"].pop("length_exception", None)
        report = validate_v5_lesson(lesson, strict_length=True)
        self.assertFalse(report.ok)
        self.assertEqual(report.length_status, "too_short")
        self.assertTrue(any("480-1000w" in e for e in report.errors))

    def test_band_word_targets_cover_bands_3_through_12_monotonically(self):
        self.assertEqual(sorted(BAND_WORD_TARGETS.keys()), list(range(3, 13)))
        targets = [BAND_WORD_TARGETS[b].target_words for b in range(3, 13)]
        self.assertEqual(targets, sorted(targets))

    def test_upgraded_cloze_items_work_as_active_coached_short_answer(self):
        signer = TokenSigner(secret="cloze-upgrade-secret")

        # 1. Vocab lesson (Band 4.1): Q1 ('type') & Q3 ('proofreader') upgraded from cloze
        vocab_engine = LessonEngine.from_file(LESSONS_DIR / "vocab_band_4_1_0001.json", SemanticGrader("local"), signer)
        r = vocab_engine.start()
        r = vocab_engine.step(r["state_token"], "read")
        # Q1 partial ("just letters") -> Try 2 full ("metal blocks for each letter") -> guided
        r = vocab_engine.step(r["state_token"], "Letters.")
        self.assertEqual(r["phase"], "ATTEMPT_2")
        self.assertEqual(r["inspector"]["verdict"], "partial")
        r = vocab_engine.step(r["state_token"], "Type means the small metal blocks, one for each letter.")
        self.assertEqual(r["inspector"]["counts"]["g"], 1)

        # 2. Text Structure (ex-process Band 10.1): Q2 upgraded from cloze ('bacteria' + 'air')
        ts_engine = LessonEngine.from_file(LESSONS_DIR / "text_structure_band_10_1_0001.json", SemanticGrader("local"), signer)
        r = ts_engine.start()
        r = ts_engine.step(r["state_token"], "read")
        # Q1 unaided
        r = ts_engine.step(r["state_token"], "It catches rags, wipes, and sticks before they jam the pumps.")
        self.assertEqual(r["inspector"]["counts"]["u"], 1)
        # Q2 partial (only names 'air') -> Try 2 adds misspelled 'bactiera' -> guided!
        r = ts_engine.step(r["state_token"], "The pumps blow air into the tank.")
        self.assertEqual(r["phase"], "ATTEMPT_2")
        self.assertEqual(r["inspector"]["verdict"], "partial")
        r = ts_engine.step(r["state_token"], "The pumps blow air to feed the bactiera that eat waste.")
        self.assertEqual(r["inspector"]["counts"]["g"], 1)

        # 3. Craft & Perspective (Band 12.1, 679w Poe): Q1 requires both halves (sound + thought)
        craft_engine = LessonEngine.from_file(LESSONS_DIR / "craft_and_perspective_band_12_1_0001.json", SemanticGrader("local"), signer)
        r = craft_engine.start()
        r = craft_engine.step(r["state_token"], "read")
        r = craft_engine.step(r["state_token"], "He kept the sound the same while constantly varying the thought.")
        self.assertEqual(r["inspector"]["counts"]["u"], 1)


if __name__ == "__main__":
    unittest.main()
