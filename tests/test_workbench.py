#!/usr/bin/env python3
"""Unit & FastAPI integration tests for Workstream A: Interactive Reading Workbench & Lesson Grade.

Covers:
- 100% catalog verbatim preservation & multi-segment (`...`) target_clue matching (all 570 items)
- Consistent Try-1 clean unmarked prose & Try-2 in-place auto-highlighting across all bands (4-12)
- Turn-3 soft clue highlighting during A/B weigh-in
- End-of-lesson Mastery & Effort Grade (`compute_lesson_grade`), including Try-1 skip/refusal penalty
- Compact per-item `item_diagnostics` persistence in SessionState (Workstream C hook)
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.engine import LessonEngine, SessionState, TokenSigner, compute_lesson_grade
from coach.grader import SemanticGrader
from coach.workbench import (
    locate_clue_targets,
    scaffolding_tier_for_grade,
    segment_passage_parts,
)
from web.app import create_app

LESSONS_DIR = REPO_ROOT / "lessons"


class TestWorkbenchCatalogInvariants(unittest.TestCase):
    def test_scaffolding_tier_mapping(self):
        for g in (4, 5, 6):
            self.assertEqual(scaffolding_tier_for_grade(g), "auto_highlight")
        for g in (7, 8, 9):
            self.assertEqual(scaffolding_tier_for_grade(g), "paragraph_spotlight")
        for g in (10, 11, 12):
            self.assertEqual(scaffolding_tier_for_grade(g), "full_section_hunt")

    def test_all_catalog_lessons_preserve_verbatim_prose_and_match_all_clue_segments(self):
        lesson_files = sorted(LESSONS_DIR.glob("*.json"))
        self.assertGreaterEqual(len(lesson_files), 100)
        total_items = 0
        for path in lesson_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            passage = data["passage"]
            ordered_keys = sorted(
                passage.keys(),
                key=lambda k: (int(m.group(1)), k) if (m := re.match(r"^part_(\d+)$", k)) else (9999, k),
            )
            shown: list[str] = []
            for item in data["items"]:
                total_items += 1
                sp = item["show_part"]
                if sp == "all":
                    vis_keys = ordered_keys
                else:
                    if sp not in shown:
                        shown.append(sp)
                    vis_keys = [k for k in ordered_keys if k in shown]
                revealed = [
                    {"key": k, "label": k.replace("_", " ").title(), "text": passage[k]}
                    for k in vis_keys
                ]
                parts = segment_passage_parts(revealed)
                for part in parts:
                    for para in part["paragraphs"]:
                        rebuilt = "".join(s["text"] + s["sep"] for s in para["sentences"])
                        self.assertEqual(
                            rebuilt,
                            para["raw_text"],
                            f"Verbatim drift in {path.name} {para['pid']}",
                        )
                clue = locate_clue_targets(item["target_clue"], parts)
                self.assertTrue(
                    clue["sentence_ids"],
                    f"{path.name} {item['id']}: target_clue matched 0 sentences",
                )
                self.assertTrue(
                    clue["paragraph_ids"],
                    f"{path.name} {item['id']}: target_clue matched 0 paragraphs",
                )
                self.assertEqual(
                    len(clue["segment_sentence_groups"]),
                    clue["segment_count"],
                    f"{path.name} {item['id']}: missed a '...' clue segment",
                )
        self.assertGreaterEqual(total_items, 500)


class TestAutoHighlightWorkbenchAndGrade(unittest.TestCase):
    def setUp(self):
        self.signer = TokenSigner(secret="workbench-test-secret")
        self.grader = SemanticGrader("local")

    def test_try1_clean_and_try2_auto_highlights_consistently_across_all_bands(self):
        for fname in (
            "inference_band_5_1_0001.json",
            "inference_band_8_1_0105.json",
            "vocab_band_9_1_0101.json",
            "argument_evidence_band_10_1_0102.json",
        ):
            engine = LessonEngine.from_file(LESSONS_DIR / fname, self.grader, self.signer)
            r = engine.start()
            r = engine.step(r["state_token"], "read")
            wb1 = r["workbench"]
            self.assertIsNone(wb1["vocab_target"], f"{fname}: Try 1 must stay unmarked")
            self.assertEqual(wb1["highlighted_sentence_ids"], [])
            self.assertEqual(wb1["spotlight_paragraph_ids"], [])
            self.assertFalse(wb1["spot_active"])

            # Miss Try 1 -> immediately auto-highlights target_clue in place (unlocked composer)
            r2 = engine.step(r["state_token"], "Completely wrong guess about outer space.")
            self.assertEqual(r2["phase"], "ATTEMPT_2")
            wb2 = r2["workbench"]
            self.assertFalse(wb2["spot_active"])
            self.assertEqual(wb2["spot_status"], "auto_highlight")
            self.assertEqual(wb2["highlight_style"], "clue")
            self.assertTrue(len(wb2["highlighted_sentence_ids"]) >= 1)

            # Miss Try 2 -> Turn 3 keeps clue softly highlighted in place
            r3 = engine.step(r2["state_token"], "Still completely wrong guess.")
            self.assertEqual(r3["phase"], "TWO_CHOICE")
            wb3 = r3["workbench"]
            self.assertEqual(wb3["highlight_style"], "weigh_in")
            self.assertTrue(len(wb3["highlighted_sentence_ids"]) >= 1)

    def test_multi_segment_clue_auto_highlights_all_segments_on_try2(self):
        engine = LessonEngine.from_file(LESSONS_DIR / "argument_evidence_band_10_1_0102.json", self.grader, self.signer)
        multi_idx = next(i for i, it in enumerate(engine.items) if "..." in it["target_clue"])
        r = engine.start()
        st = self.signer.verify_state(r["state_token"])
        st.item_index = multi_idx
        st.phase = "ATTEMPT_1"
        st.shown_parts = list(engine.lesson["passage"].keys())
        tok = self.signer.sign_state(st)

        r2 = engine.step(tok, "Random unrelated answer about Mars.")
        self.assertEqual(r2["phase"], "ATTEMPT_2")
        structured = segment_passage_parts(r2["revealed_passages"])
        clue = locate_clue_targets(engine.items[multi_idx]["target_clue"], structured)
        self.assertGreater(clue["segment_count"], 1)
        self.assertEqual(r2["workbench"]["highlighted_sentence_ids"], clue["sentence_ids"])

    def test_lesson_grade_rewards_real_effort_and_penalizes_try1_skip_gaming(self):
        # Strong student: 4 unaided + 1 coached (real Try 1) = 96% A
        strong = compute_lesson_grade(
            [
                {"item": 1, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False},
                {"item": 2, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False},
                {"item": 3, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False},
                {"item": 4, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False},
                {"item": 5, "outcome": "guided", "a1": "partial", "a2": "correct", "wc": False},
            ],
            total_items=5,
        )
        self.assertEqual(strong["percent"], 96)
        self.assertEqual(strong["letter"], "A")
        self.assertEqual(strong["try1_skips"], 0)

        # Student who skips Try 1 ('idk') on all 5 to get highlights -> 60% D- with 5 skips flagged!
        skipper = compute_lesson_grade(
            [
                {"item": i, "outcome": "guided", "a1": "refusal", "a2": "correct", "wc": False}
                for i in range(1, 6)
            ],
            total_items=5,
        )
        self.assertEqual(skipper["percent"], 60)
        self.assertEqual(skipper["letter"], "D-")
        self.assertEqual(skipper["try1_skips"], 5)
        self.assertTrue(all(it["status"] == "guided_low" for it in skipper["items"]))

        # Double-skip miss (no effort) scores 0 vs. honest miss (5) vs. weigh-in caught (10)
        mixed = compute_lesson_grade(
            [
                {"item": 1, "outcome": "miss", "a1": "refusal", "a2": "refusal", "wc": False},
                {"item": 2, "outcome": "miss", "a1": "miss", "a2": "miss", "wc": False},
                {"item": 3, "outcome": "miss", "a1": "miss", "a2": "partial", "wc": True},
                {"item": 4, "outcome": "unaided", "a1": "correct", "a2": "", "wc": False},
                {"item": 5, "outcome": "guided", "a1": "true_off_target", "a2": "correct", "wc": False},
            ],
            total_items=5,
        )
        self.assertEqual([it["points"] for it in mixed["items"]], [0, 5, 10, 20, 16])
        self.assertEqual(mixed["percent"], 51)
        self.assertEqual(mixed["letter"], "F")

    def test_item_diagnostics_and_grade_persisted_on_done_and_backward_compatible(self):
        legacy = SessionState.from_dict({"lesson_id": "inference_band_5_1_0001", "phase": "ATTEMPT_1"})
        self.assertEqual(legacy.spot_status, "")
        self.assertEqual(legacy.item_diagnostics, [])
        self.assertEqual(legacy.attempt_2_verdict, "")

        engine = LessonEngine.from_file(LESSONS_DIR / "inference_band_5_1_0001.json", self.grader, self.signer)
        r = engine.start()
        r = engine.step(r["state_token"], "read")
        # Q1: unaided (20)
        r = engine.step(r["state_token"], "The milk is warm and the ice cream is soft.")
        # Q2: partial -> guided (16)
        r = engine.step(r["state_token"], "To tell the manager.")
        r = engine.step(r["state_token"], "To tell the manager that the food in the cooler is warm.")
        # Q3: double miss -> weigh-in caught (10)
        r = engine.step(r["state_token"], "wrong 1")
        r = engine.step(r["state_token"], "wrong 2")
        r = engine.step(r["state_token"], engine.items[2]["two_choices"]["correct_key"])
        # Q4: skip Try 1 ('idk') -> guided (12)
        r = engine.step(r["state_token"], "idk")
        r = engine.step(r["state_token"], "to fix the freezere")
        # Q5: unaided (20)
        r = engine.step(r["state_token"], "He opens the same cooler where Mia found the warm food.")

        self.assertEqual(r["phase"], "DONE")
        self.assertIn("call your teacher over", r["messages"][-1]["text"].lower())
        diags = r["summary"]["item_diagnostics"]
        self.assertEqual(len(diags), 5)
        self.assertEqual(diags[0]["outcome"], "unaided")
        self.assertEqual(diags[1]["a1"], "partial")
        self.assertEqual(diags[2]["wc"], True)
        self.assertEqual(diags[3]["a1"], "refusal")
        grade = r["summary"]["grade"]
        # 20 + 16 + 10 + 12 + 20 = 78% (C+)
        self.assertEqual(grade["points"], 78)
        self.assertEqual(grade["percent"], 78)
        self.assertEqual(grade["letter"], "C+")
        self.assertEqual(grade["try1_skips"], 1)


class TestWebWorkbenchEndpoint(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            lessons_dir=LESSONS_DIR,
            session_secret="test-workbench-web-secret-12345",
            teacher_pin="1234",
            backend="local",
            app_env="dev",
            load_env_file=False,
        )
        self.client = TestClient(self.app)

    def test_web_workbench_auto_highlights_on_try2_and_serves_panel_ui(self):
        start = self.client.post("/api/start", json={"lesson_id": "argument_evidence_band_10_1_0102"}).json()
        self.assertIn("workbench", start)
        self.assertEqual(start["workbench"]["parts"], [])

        r1 = self.client.post("/api/step", json={"state_token": start["state_token"], "answer": "read"}).json()
        self.assertEqual(r1["phase"], "ATTEMPT_1")
        self.assertEqual(len(r1["workbench"]["parts"]), 1)
        self.assertEqual(r1["workbench"]["highlighted_sentence_ids"], [])

        # Fail Try 1 on Band 10 -> immediately auto-highlights clue in place (no button lock)
        r2 = self.client.post(
            "/api/step",
            json={"state_token": r1["state_token"], "answer": "Random wrong answer about Mars."},
        ).json()
        self.assertEqual(r2["phase"], "ATTEMPT_2")
        self.assertFalse(r2["workbench"]["spot_active"])
        self.assertEqual(r2["workbench"]["spot_status"], "auto_highlight")
        self.assertTrue(len(r2["workbench"]["highlighted_sentence_ids"]) >= 1)

        html = self.client.get("/").text
        self.assertIn('id="passagePanel"', html)
        self.assertIn('id="spotBanner"', html)
        js = self.client.get("/static/student.js").text
        self.assertIn("Call your teacher over now", js)


if __name__ == "__main__":
    unittest.main()
