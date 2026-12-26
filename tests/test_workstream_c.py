#!/usr/bin/env python3
"""Unit & FastAPI integration tests for Workstream C:
- End-of-lesson Coach's Habit Debrief (`build_habit_debrief`)
- 6-skill `CarryState` health vector & skill-aware routing (`progression.py`, `catalog.py`)
- 5-second Classroom Triage in `/api/teacher/decode` (`web/app.py`, `/teacher`)
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.catalog import LessonCatalog
from coach.engine import LessonEngine, SessionState, TokenSigner, build_habit_debrief
from coach.grader import SemanticGrader
from coach.progression import (
    DEFAULT_CARRY,
    EMPTY_SKILL_VECTOR,
    CarryState,
    LessonOutcome,
    evaluate_progression,
)
from web.app import create_app

LESSONS_DIR = REPO_ROOT / "lessons"


class TestHabitDebrief(unittest.TestCase):
    def test_debrief_detects_key_student_reading_habits(self):
        # 1. Strong unaided
        d_strong = build_habit_debrief(
            [{"item": i, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0} for i in range(1, 6)],
            skill_name="Making Inferences",
        )
        self.assertEqual(d_strong["pattern"], "strong_unaided")

        # 2. Try-1 skip habit
        d_skip = build_habit_debrief(
            [
                {"item": 1, "outcome": "guided", "a1": "refusal", "a2": "correct", "wc": False, "yc": 0},
                {"item": 2, "outcome": "guided", "a1": "refusal", "a2": "correct", "wc": False, "yc": 0},
                {"item": 3, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
                {"item": 4, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
                {"item": 5, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
            ],
            skill_name="Word Meaning in Context",
        )
        self.assertEqual(d_skip["pattern"], "try1_skip_habit")
        self.assertIn("skipped try 1", d_skip["body"].lower())

        # 3. True off-target pattern
        d_off = build_habit_debrief(
            [
                {"item": 1, "outcome": "guided", "a1": "true_off_target", "a2": "correct", "wc": False, "yc": 0},
                {"item": 2, "outcome": "guided", "a1": "true_off_target", "a2": "correct", "wc": False, "yc": 0},
                {"item": 3, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
                {"item": 4, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
                {"item": 5, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
            ],
            skill_name="Evaluating Claims & Evidence",
        )
        self.assertEqual(d_off["pattern"], "true_off_target_pattern")

        # 4. Recognition-vs-writing gap
        d_gap = build_habit_debrief(
            [
                {"item": 1, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
                {"item": 2, "outcome": "miss", "a1": "miss", "a2": "miss", "wc": True, "yc": 0},
                {"item": 3, "outcome": "miss", "a1": "miss", "a2": "miss", "wc": True, "yc": 0},
                {"item": 4, "outcome": "guided", "a1": "partial", "a2": "correct", "wc": False, "yc": 0},
                {"item": 5, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False, "yc": 0},
            ],
            skill_name="Making Inferences",
        )
        self.assertEqual(d_gap["pattern"], "recognition_vs_writing_gap")

        # 5. Copy-paste habit
        d_cp = build_habit_debrief(
            [{"item": i, "outcome": "guided", "a1": "copy_paste", "a2": "correct", "wc": False, "yc": 1} for i in range(1, 6)],
            skill_name="Central Idea",
            yellow_cards=3,
        )
        self.assertEqual(d_cp["pattern"], "copy_paste_habit")

    def test_done_summary_includes_debrief(self):
        signer = TokenSigner("debrief-secret")
        engine = LessonEngine.from_file(LESSONS_DIR / "inference_band_5_1_0001.json", SemanticGrader("local"), signer)
        r = engine.start()
        r = engine.step(r["state_token"], "read")
        for ans in (
            "The milk is warm and the ice cream is soft.",
            "To tell the manager that the food in the cooler is warm.",
            "She keeps the diner closed because the food is warm and unsafe to serve.",
            "to fix the freezere",
            "He opens the same cooler where Mia found the warm food.",
        ):
            r = engine.step(r["state_token"], ans)
        self.assertEqual(r["phase"], "DONE")
        self.assertIn("debrief", r["summary"])
        self.assertEqual(r["summary"]["debrief"]["pattern"], "strong_unaided")


class TestSixSkillCarryAndRouting(unittest.TestCase):
    def test_carry_state_backward_compatible_8_and_9_part_serialization(self):
        # Legacy 8-part string parses with empty 6-skill vector and serializes identically
        c_old = CarryState.parse("s3,w1m,d0,m1,wc0,yc0,ld-,h-")
        self.assertEqual(c_old.skills, EMPTY_SKILL_VECTOR)
        self.assertEqual(c_old.serialize(), "s3,w1m,d0,m1,wc0,yc0,ld-,h-")

        # 9-part string with skill health vector round-trips cleanly
        c_new = CarryState(seq=4, window="1m0", skills="1m0---")
        raw = c_new.serialize()
        self.assertTrue(raw.endswith(",sk1m0---"))
        self.assertEqual(CarryState.parse(raw), c_new)

        # Invalid skill vector rejected
        with self.assertRaises(ValueError):
            CarryState.parse("s1,w-,d0,m0,wc0,yc0,ld-,h-,sk123")

    def test_up_requires_two_distinct_skills_when_skill_tracking_is_active(self):
        # 1st Clear on vocab -> sk1-----
        o1 = LessonOutcome("vocab_band_8_1_0102", done=5, u=4, g=1, x=0, wc=0, yc=0, anchor="u", carry=DEFAULT_CARRY)
        p1 = evaluate_progression(o1, current_band=8, rung_length=12, skill="vocab")
        self.assertEqual(p1.decision, "STAY")
        self.assertEqual(p1.next_carry.skills, "1-----")

        # 2nd Clear on the SAME skill (vocab again) -> STAY with needs_second_skill_clear!
        o2 = LessonOutcome("vocab_band_8_2_0107", done=5, u=5, g=0, x=0, wc=0, yc=0, anchor="u", carry=p1.next_carry_str)
        p2 = evaluate_progression(o2, current_band=8, rung_length=12, skill="vocab")
        self.assertEqual(p2.decision, "STAY")
        self.assertIn("needs_second_skill_clear", p2.flags)
        self.assertEqual(p2.next_band, 8)

        # Clear on a 2nd DISTINCT skill (main_idea) -> UP to Band 9 and skill vector resets!
        o3 = LessonOutcome("main_idea_band_8_1_0104", done=5, u=4, g=0, x=1, wc=1, yc=0, anchor="u", carry=p2.next_carry_str)
        p3 = evaluate_progression(o3, current_band=8, rung_length=12, skill="main_idea")
        self.assertEqual(p3.decision, "UP")
        self.assertEqual(p3.next_band, 9)
        self.assertEqual(p3.next_carry.skills, EMPTY_SKILL_VECTOR)

    def test_isolated_skill_bottleneck_targets_same_band_before_demoting(self):
        # Student cleared vocab (1), frustrated on inference (0), then frustrates on argument_evidence (0)
        # -> Isolated bottleneck protection keeps student at Band 8 and recommends argument_evidence!
        c_prior = CarryState(seq=3, window="10", skills="1-0---", max_seq=12)
        o_frust = LessonOutcome(
            "argument_evidence_band_8_1_0101",
            done=5, u=1, g=1, x=3, wc=2, yc=0, anchor="x",
            carry=c_prior.serialize(),
        )
        p_iso = evaluate_progression(o_frust, current_band=8, rung_length=12, skill="argument_evidence")
        self.assertEqual(p_iso.decision, "STAY")
        self.assertEqual(p_iso.next_band, 8)
        self.assertIn("skill_bottleneck:argument_evidence", p_iso.flags)
        self.assertEqual(p_iso.recommended_skill, "argument_evidence")
        self.assertEqual(p_iso.next_carry.skills, "1-0-0-")

        # If they frustrate AGAIN on that same bottleneck skill (Rung 2 retry), allow real DOWN to Band 7
        o_retry_fail = LessonOutcome(
            "argument_evidence_band_8_2_0108",
            done=5, u=0, g=1, x=4, wc=1, yc=0, anchor="x",
            carry=p_iso.next_carry_str,
        )
        p_down = evaluate_progression(o_retry_fail, current_band=8, rung_length=12, skill="argument_evidence")
        self.assertEqual(p_down.decision, "DOWN")
        self.assertEqual(p_down.next_band, 7)
        self.assertEqual(p_down.next_carry.skills, EMPTY_SKILL_VECTOR)

    def test_catalog_next_lesson_for_carry_visits_unseen_skills_and_targets_bottleneck(self):
        cat = LessonCatalog.from_dir(LESSONS_DIR, validate=False)
        # Started at Band 8 Lesson 5 (inference) -> next unseen after seq 5 is Lesson 6 (text_structure)
        nxt1 = cat.next_lesson_for_carry(
            band=8, seq=6, skills="--m---",
            completed_lesson_id="inference_band_8_1_0105", completed_seq=5,
        )
        self.assertEqual(nxt1.rung_seq, 6)
        self.assertEqual(nxt1.skill, "text_structure")

        # After Lesson 6 (text_structure), unseen skills remain in Rung 1 (Lessons 1-4) -> wraps to Lesson 1!
        nxt2 = cat.next_lesson_for_carry(
            band=8, seq=7, skills="--mm--",
            completed_lesson_id="text_structure_band_8_1_0106", completed_seq=6,
        )
        self.assertEqual(nxt2.rung_seq, 1)
        self.assertEqual(nxt2.skill, "argument_evidence")

        # Bottleneck preferred_skill="inference" after Rung 1 inference -> selects Rung 2 inference!
        nxt_b = cat.next_lesson_for_carry(
            band=8, seq=4, skills="1-0---",
            preferred_skill="inference",
            completed_lesson_id="inference_band_8_1_0105", completed_seq=5,
        )
        self.assertEqual(nxt_b.skill, "inference")
        self.assertNotEqual(nxt_b.lesson_id, "inference_band_8_1_0105")
        self.assertGreaterEqual(nxt_b.rung_seq or 0, 7)


class TestTeacherClassTriageEndpoint(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            lessons_dir=LESSONS_DIR,
            session_secret="test-workstream-c-secret-123456",
            teacher_pin="1234",
            backend="local",
            app_env="dev",
            load_env_file=False,
        )
        self.client = TestClient(self.app)
        self.rt = self.app.state.runtime

    def test_teacher_decode_returns_5_second_class_triage_rollup(self):
        login = self.client.post("/api/teacher/login", json={"pin": "1234"})
        self.assertEqual(login.status_code, 200)

        ts = int(time.time()) - 86400
        # 1. Clear on vocab
        t1 = self.rt.signer.sign_ticket(
            SessionState(
                lesson_id="vocab_band_8_1_0102",
                phase="DONE",
                results=["unaided", "unaided", "unaided", "unaided", "guided"],
                carry="s2,w-,d0,m0,wc0,yc0,ld-,h-",
            ),
            timestamp=ts,
        )
        # 2. Frustration on inference with writing gap (x=3, wc=2)
        t2 = self.rt.signer.sign_ticket(
            SessionState(
                lesson_id="inference_band_8_1_0105",
                phase="DONE",
                results=["miss", "unaided", "miss", "guided", "miss"],
                weigh_in_caught=2,
                carry="s5,w-,d0,m0,wc1,yc0,ld-,h-",
            ),
            timestamp=ts,
        )
        # 3. Frustration on inference (isolated bottleneck after clearing vocab)
        t3 = self.rt.signer.sign_ticket(
            SessionState(
                lesson_id="inference_band_8_1_0105",
                phase="DONE",
                results=["miss", "miss", "miss", "guided", "unaided"],
                weigh_in_caught=1,
                carry="s5,w10,d0,m0,wc0,yc0,ld-,h-,sk1-----",
            ),
            timestamp=ts,
        )
        # 4. Held student (2 consecutive downs)
        t4 = self.rt.signer.sign_ticket(
            SessionState(
                lesson_id="main_idea_band_8_1_0104",
                phase="DONE",
                results=["miss", "miss", "miss", "miss", "guided"],
                carry="s4,w0,d1,m0,wc0,yc0,ld-,h-",
            ),
            timestamp=ts,
        )
        # 5. Invalid ticket
        t5 = "v5|from=bogus|sig=bad"

        resp = self.client.post("/api/teacher/decode", json={"tickets": [t1, t2, t3, t4, t5]})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["results"]), 5)
        triage = body["triage"]

        self.assertEqual(triage["total_tickets"], 5)
        self.assertEqual(triage["valid_count"], 4)
        self.assertEqual(triage["invalid_count"], 1)
        self.assertEqual(triage["buckets"]["1"], 1)
        self.assertEqual(triage["buckets"]["0"], 3)
        self.assertEqual(triage["filter_counts"]["held"], 1)
        self.assertEqual(triage["filter_counts"]["frustration"], 3)
        self.assertEqual(triage["filter_counts"]["writing_gap"], 1)
        self.assertEqual(triage["filter_counts"]["bottleneck"], 1)
        self.assertEqual(triage["filter_counts"]["clear"], 1)

        # Inference should be ranked #1 bottleneck skill (2 frustrations)
        self.assertEqual(triage["by_skill"][0]["skill"], "inference")
        self.assertEqual(triage["by_skill"][0]["frustration"], 2)
        self.assertIn("Making Inferences", triage["mini_lesson_hint"])

        # Teacher HTML & JS expose triage container and filter bar
        html = self.client.get("/teacher").text
        self.assertIn('id="triageSummary"', html)
        self.assertIn('id="decodeFilterBar"', html)


if __name__ == "__main__":
    unittest.main()
