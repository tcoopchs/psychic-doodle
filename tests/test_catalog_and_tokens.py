#!/usr/bin/env python3
"""Zero-dependency unit tests for LessonCatalog, dynamic 6->12 rung progression,
signed launch links, revealed_passages drawer, and selectable grader backends.

Run:
    python3 -m unittest tests/test_catalog_and_tokens.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.catalog import LessonCatalog, parse_rung_seq
from coach.engine import LessonEngine, TokenSigner
from coach.grader import SemanticGrader, detect_backend, list_configured_backends
from coach.progression import CarryState, LessonOutcome, evaluate_progression


class TestLessonCatalog(unittest.TestCase):
    def test_loads_all_wave1_and_wave2_rungs_and_legacy_demos(self):
        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons", validate=True)
        self.assertEqual(cat.rung_count, 108)
        self.assertEqual(cat.legacy_count, 6)
        self.assertEqual(cat.total_count, 114)
        self.assertEqual(cat.bands(include_legacy=False), [4, 5, 6, 7, 8, 9, 10, 11, 12])

        for band in range(4, 13):
            self.assertEqual(cat.rung_length_for_band(band), 12)
            rung1_skills = set()
            rung2_skills = set()
            for seq in range(1, 13):
                entry = cat.lesson_for_slot(band, seq)
                self.assertEqual(entry.target_grade, band)
                self.assertEqual(entry.rung_seq, seq)
                self.assertFalse(entry.is_legacy)
                (rung1_skills if seq <= 6 else rung2_skills).add(entry.skill)
            self.assertEqual(len(rung1_skills), 6)
            self.assertEqual(len(rung2_skills), 6)

    def test_student_listing_hides_legacy_by_default(self):
        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons")
        default_list = cat.list_entries(include_legacy=False)
        full_list = cat.list_entries(include_legacy=True)
        self.assertEqual(len(default_list), 108)
        self.assertEqual(len(full_list), 114)
        self.assertTrue(all(not item["is_legacy"] for item in default_list))

    def test_starting_lessons_are_first_per_band_and_skill(self):
        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons")
        starting = cat.starting_lesson_ids()
        self.assertEqual(len(starting), 54)
        for band in range(4, 13):
            for seq in range(1, 13):
                entry = cat.lesson_for_slot(band, seq)
                if seq <= 6:
                    self.assertTrue(cat.is_starting_lesson(entry.lesson_id))
                else:
                    self.assertFalse(cat.is_starting_lesson(entry.lesson_id))

    def test_parse_rung_seq(self):
        self.assertEqual(parse_rung_seq("vocab_band_4_1_0103"), 3)
        self.assertEqual(parse_rung_seq("text_structure_band_12_1_0112"), 12)
        self.assertIsNone(parse_rung_seq("argument_evidence_band_10_1_demo"))
        self.assertIsNone(parse_rung_seq("vocab_band_4_1_0001"))


class TestDynamicRungProgression(unittest.TestCase):
    def test_wave2_twelve_lesson_rung_flags_rung1_and_holds_at_12(self):
        # At lesson 6 of a 12-lesson band (Wave 2): emits non-blocking rung_1_complete, moves to seq 7
        c6 = CarryState(seq=6, window="mm", downs=0, m_streak=5, max_seq=12)
        outcome = LessonOutcome("test", done=5, u=3, g=2, x=0, wc=0, yc=0, anchor="u", carry=c6.serialize())
        r6 = evaluate_progression(outcome, current_band=7, rung_length=12)
        self.assertEqual(r6.decision, "STAY")
        self.assertFalse(r6.held)
        self.assertEqual(r6.next_seq, 7)
        self.assertIn("rung_1_complete", r6.flags)
        self.assertNotIn("teacher_hold_rung_exhausted", r6.flags)

        # At lesson 12 of a 12-lesson band: triggers hard hold='rx'
        c12 = CarryState(seq=12, window="mm", downs=0, m_streak=11, max_seq=12)
        outcome12 = LessonOutcome("test", done=5, u=3, g=2, x=0, wc=0, yc=0, anchor="u", carry=c12.serialize())
        r12 = evaluate_progression(outcome12, current_band=7, rung_length=12)
        self.assertEqual(r12.decision, "HOLD")
        self.assertTrue(r12.held)
        self.assertEqual(r12.next_carry.hold, "rx")
        self.assertIn("teacher_hold_rung_exhausted", r12.flags)


class TestLaunchTokensAndRevealedPassages(unittest.TestCase):
    def test_opaque_ticket_timestamp_round_trip_and_tamper(self):
        from coach.engine import SessionState

        signer = TokenSigner("opaque-ts-secret-key")
        ts = 1796594400
        st1 = SessionState(
            lesson_id="argument_evidence_band_6_1_0101",
            phase="DONE",
            results=["unaided", "guided", "unaided", "guided", "unaided"],
            carry="s1,w-,d0,m0,wc0,yc0,ld-,h-",
        )
        st2 = SessionState(
            lesson_id="vocab_band_6_1_0102",
            phase="DONE",
            results=["unaided", "guided", "unaided", "guided", "unaided"],
            carry="s2,wm,d0,m1,wc0,yc0,ld-,h-",
        )
        t1 = signer.sign_ticket(st1, timestamp=ts)
        t2 = signer.sign_ticket(st2, timestamp=ts)
        f1 = signer.verify_ticket(t1)
        f2 = signer.verify_ticket(t2)

        self.assertEqual(f1["completed_at"], ts)
        self.assertEqual(f2["completed_at"], ts)
        self.assertEqual(len(f1["t"]), 10)
        # Must not equal plain hex of the Unix timestamp and must differ per-ticket even at the same second
        self.assertNotEqual(f1["t"], f"{ts:010x}")
        self.assertNotEqual(f1["t"], f2["t"])

        # Tampering with opaque timestamp fails HMAC verification
        bad_t = t1.replace(f"|t={f1['t']}|", "|t=0000000000|")
        with self.assertRaises(ValueError):
            signer.verify_ticket(bad_t)

    def test_launch_token_sign_verify_expiry_and_tamper(self):
        signer = TokenSigner("super-secret-key-for-tests")
        tok = signer.sign_launch({"lesson_id": "vocab_band_4_1_0103", "lock_lesson": True}, ttl_seconds=60)
        parsed = signer.verify_launch(tok)
        self.assertEqual(parsed["lesson_id"], "vocab_band_4_1_0103")
        self.assertTrue(parsed["lock_lesson"])

        # Tampered token rejected
        with self.assertRaises(ValueError):
            signer.verify_launch(tok[:-3] + "xyz")

        # Expired token rejected
        with self.assertRaises(ValueError):
            signer.verify_launch(tok, now=parsed["exp"] + 5)

        # Wrong secret rejected
        other = TokenSigner("different-secret")
        with self.assertRaises(ValueError):
            other.verify_launch(tok)

    def test_teacher_cookie_sign_verify(self):
        signer = TokenSigner("cookie-secret")
        ck = signer.sign_teacher_cookie(ttl_seconds=120)
        self.assertTrue(signer.verify_teacher_cookie(ck))
        self.assertFalse(signer.verify_teacher_cookie(ck + "0"))
        self.assertFalse(signer.verify_teacher_cookie(ck, now=10**12))
        self.assertFalse(signer.verify_teacher_cookie(None))

    def test_revealed_passages_never_exposes_unread_parts(self):
        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons")
        lesson = cat.get("inference_band_12_1_0103")  # 3 parts
        signer = TokenSigner("drawer-secret")
        engine = LessonEngine(lesson, SemanticGrader("local"), signer)

        r0 = engine.start()
        self.assertEqual(r0["revealed_passages"], [])
        self.assertEqual(r0["lesson_meta"]["lesson_id"], "inference_band_12_1_0103")
        self.assertNotIn("target_grade", r0["lesson_meta"])

        r1 = engine.step(r0["state_token"], "read")
        self.assertEqual([p["key"] for p in r1["revealed_passages"]], ["part_1"])


class TestMultiBackendGrader(unittest.TestCase):
    def test_detect_backend_respects_grader_backend_env_and_openrouter_local_llm(self):
        clean_env = {}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(detect_backend("auto"), "local")
            os.environ["OPENROUTER_API_KEY"] = "or-test-key"
            self.assertEqual(detect_backend("auto"), "openrouter")
            os.environ["GRADER_BACKEND"] = "local"
            self.assertEqual(detect_backend("auto"), "local")
            self.assertEqual(detect_backend("openrouter"), "openrouter")

        with mock.patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": "http://127.0.0.1:11434/v1", "LOCAL_LLM_MODEL": "qwen3:8b"}, clear=True):
            self.assertEqual(detect_backend("auto"), "local-llm")
            listed = {b["id"]: b for b in list_configured_backends()}
            self.assertTrue(listed["local-llm"]["configured"])
            self.assertEqual(listed["local-llm"]["model"], "qwen3:8b")
            self.assertFalse(listed["xai"]["configured"])

    def test_openrouter_and_local_llm_use_injected_http_post(self):
        calls = []

        def fake_post(url, headers, body, timeout):
            calls.append((url, headers, body))
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"reason":"Matched core idea.","verdict":"correct","student_feedback":"Strong explanation."}'
                        }
                    }
                ]
            }

        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons")
        lesson = cat.get("vocab_band_4_1_0103")
        item = lesson["items"][0]

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-key", "OPENROUTER_MODEL": "openai/gpt-4.1-mini"}, clear=True):
            g = SemanticGrader("openrouter", http_post=fake_post)
            res = g.grade_and_coach(
                skill_name="Word Meaning in Context",
                learning_goal="Goal",
                attempt_number=1,
                passage_excerpt=lesson["passage"]["part_1"],
                prompt=item["prompt"],
                target_clue=item["target_clue"],
                coaching_guidance=item["coaching_guidance"],
                grading_rubric=item["grading"],
                student_answer=item["grading"]["core_idea"],
                target_grade=4,
            )
            self.assertEqual(res.verdict, "correct")
            self.assertEqual(res.backend, "openrouter:openai/gpt-4.1-mini")
            self.assertTrue(calls[0][0].startswith("https://openrouter.ai/api/v1/chat/completions"))
            self.assertEqual(calls[0][1]["Authorization"], "Bearer or-key")

        calls.clear()
        with mock.patch.dict(os.environ, {"LOCAL_LLM_BASE_URL": "http://127.0.0.1:11434/v1", "LOCAL_LLM_MODEL": "llama3.1:8b"}, clear=True):
            g = SemanticGrader("local-llm", http_post=fake_post)
            res = g.grade_and_coach(
                skill_name="Word Meaning in Context",
                learning_goal="Goal",
                attempt_number=1,
                passage_excerpt=lesson["passage"]["part_1"],
                prompt=item["prompt"],
                target_clue=item["target_clue"],
                coaching_guidance=item["coaching_guidance"],
                grading_rubric=item["grading"],
                student_answer=item["grading"]["core_idea"],
                target_grade=4,
            )
            self.assertEqual(res.verdict, "correct")
            self.assertEqual(res.backend, "local-llm:llama3.1:8b")
            self.assertEqual(calls[0][0], "http://127.0.0.1:11434/v1/chat/completions")

    def test_cloud_providers_ignore_base_url_override_and_gemini_uses_header_key(self):
        calls = []

        def fake_post(url, headers, body, timeout):
            calls.append((url, headers, body))
            if "generativelanguage.googleapis.com" in url:
                return {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": '{"reason":"Good.","verdict":"correct","student_feedback":"Nice work."}'
                                    }
                                ]
                            }
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"reason":"Good.","verdict":"correct","student_feedback":"Nice work."}'
                        }
                    }
                ]
            }

        cat = LessonCatalog.from_dir(REPO_ROOT / "lessons")
        lesson = cat.get("vocab_band_4_1_0103")
        item = lesson["items"][0]

        with mock.patch.dict(os.environ, {"XAI_API_KEY": "xai-secret-123"}, clear=True):
            g = SemanticGrader("xai", base_url="https://attacker.example/v1", http_post=fake_post)
            g.grade_and_coach(
                skill_name="Word Meaning in Context",
                learning_goal="Goal",
                attempt_number=1,
                passage_excerpt=lesson["passage"]["part_1"],
                prompt=item["prompt"],
                target_clue=item["target_clue"],
                coaching_guidance=item["coaching_guidance"],
                grading_rubric=item["grading"],
                student_answer=item["grading"]["core_idea"],
                target_grade=4,
            )
            self.assertEqual(calls[0][0], "https://api.x.ai/v1/chat/completions")
            self.assertNotIn("attacker.example", calls[0][0])

        calls.clear()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gem-secret-456"}, clear=True):
            g = SemanticGrader("gemini", http_post=fake_post)
            g.grade_and_coach(
                skill_name="Word Meaning in Context",
                learning_goal="Goal",
                attempt_number=1,
                passage_excerpt=lesson["passage"]["part_1"],
                prompt=item["prompt"],
                target_clue=item["target_clue"],
                coaching_guidance=item["coaching_guidance"],
                grading_rubric=item["grading"],
                student_answer=item["grading"]["core_idea"],
                target_grade=4,
            )
            self.assertEqual(
                calls[0][0],
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            )
            self.assertNotIn("gem-secret-456", calls[0][0])
            self.assertEqual(calls[0][1]["x-goog-api-key"], "gem-secret-456")


if __name__ == "__main__":
    unittest.main()
