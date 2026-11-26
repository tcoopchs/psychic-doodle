#!/usr/bin/env python3
"""Instant $0 unit tests for the v2 Band Progression Engine, v5 tickets, and simulator.

Run:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.engine import LessonEngine, TokenSigner
from coach.grader import SemanticGrader
from coach.progression import (
    DEFAULT_CARRY,
    CarryState,
    LessonOutcome,
    classify_lesson,
    evaluate_progression,
)
from coach.simulator import default_personas, format_report, run_persona

LESSON_PATH = REPO_ROOT / "lessons" / "argument_evidence_band_10_1_demo.json"


def _make_outcome(
    u: int,
    g: int,
    x: int,
    *,
    wc: int = 0,
    yc: int = 0,
    anchor: str | None = None,
    carry: str = DEFAULT_CARRY,
    stopped: bool = False,
) -> LessonOutcome:
    done = u + g + x
    if anchor is None:
        if done == 0:
            anchor = "-"
        elif u > 0:
            anchor = "u"
        elif g > 0:
            anchor = "g"
        else:
            anchor = "x"
    return LessonOutcome(
        lesson_id="test_lesson",
        done=done,
        u=u,
        g=g,
        x=x,
        wc=wc,
        yc=yc,
        anchor=anchor,
        carry=carry,
        stopped=stopped,
    )


class TestCarryStateSerialization(unittest.TestCase):
    def test_round_trip_and_initial_defaults(self):
        c = CarryState.initial()
        raw = c.serialize()
        self.assertEqual(raw, "s1,w-,d0,m0,wc0,yc0,ld-,h-")
        self.assertEqual(CarryState.parse(raw), c)
        self.assertNotIn("|", raw)
        self.assertNotIn("=", raw)

        populated = CarryState(
            seq=4,
            window="1m0",
            downs=1,
            m_streak=2,
            wc_streak=1,
            yc_streak=2,
            last_move_day="20261126",
            hold="2d",
        )
        self.assertEqual(CarryState.parse(populated.serialize()), populated)

    def test_legacy_carry_normalizes_to_initial(self):
        self.assertEqual(CarryState.parse("1.0..0"), CarryState.initial())
        self.assertEqual(CarryState.parse(""), CarryState.initial())
        self.assertEqual(CarryState.parse(None), CarryState.initial())

    def test_malformed_carry_raises(self):
        with self.assertRaises(ValueError):
            CarryState.parse("bad,carry")
        with self.assertRaises(ValueError):
            CarryState(seq=7)
        with self.assertRaises(ValueError):
            CarryState(window="1m01")


class TestBucketingRules(unittest.TestCase):
    def test_four_unaided_one_miss_counts_as_clear(self):
        # Owner decision #1: u=4, g=0, x=1 -> Clear ('1')
        bucket, flags, _ = classify_lesson(_make_outcome(4, 0, 1, anchor="u"))
        self.assertEqual(bucket, "1")
        self.assertEqual(flags, [])

        # Even if the single miss happened to be Q1, 4/5 unaided is still Clear ('1')
        bucket_anx, _, _ = classify_lesson(_make_outcome(4, 0, 1, anchor="x"))
        self.assertEqual(bucket_anx, "1")

    def test_guided_never_earns_clear_and_never_punishes(self):
        # 3u + 2g -> Stay ('m')
        self.assertEqual(classify_lesson(_make_outcome(3, 2, 0))[0], "m")
        # 0u + 5g -> Stay ('m'), never Frustration
        self.assertEqual(classify_lesson(_make_outcome(0, 5, 0, anchor="g"))[0], "m")
        # 4u + 1g (even with guided anchor!) -> Clear ('1')
        self.assertEqual(classify_lesson(_make_outcome(4, 1, 0, anchor="g"))[0], "1")

    def test_anchor_is_tie_breaker_on_three_of_five(self):
        # Owner decision #3: at u+g == 3 (x == 2), Q1 anchor miss tips 'm' -> '0'
        for u, g in ((3, 0), (2, 1), (1, 2), (0, 3)):
            if u > 0:
                self.assertEqual(classify_lesson(_make_outcome(u, g, 2, anchor="u"))[0], "m")
            if g > 0:
                self.assertEqual(classify_lesson(_make_outcome(u, g, 2, anchor="g"))[0], "m")
            self.assertEqual(classify_lesson(_make_outcome(u, g, 2, anchor="x"))[0], "0")

    def test_exhaustive_five_item_partition(self):
        # Verify every valid (u, g, x, anchor) tuple classifies cleanly with zero errors
        checked = 0
        for u in range(6):
            for g in range(6 - u):
                x = 5 - u - g
                valid_anchors = [code for code, count in (("u", u), ("g", g), ("x", x)) if count > 0]
                for an in valid_anchors:
                    bucket, _, _ = classify_lesson(_make_outcome(u, g, x, anchor=an))
                    self.assertIn(bucket, ("1", "m", "0"))
                    if u >= 4:
                        self.assertEqual(bucket, "1")
                    elif x >= 3 or (x == 2 and an == "x"):
                        self.assertEqual(bucket, "0")
                    else:
                        self.assertEqual(bucket, "m")
                    checked += 1
        self.assertEqual(checked, 45)  # Total valid (u,g,x,anchor) tuples for 5 items


class TestProgressionTransitionsAndFlags(unittest.TestCase):
    def test_single_catastrophic_lesson_does_not_demote(self):
        # Owner decision #2: x=5, wc=0 still requires 2-of-3 in case of a bad day
        res = evaluate_progression(
            _make_outcome(0, 0, 5, wc=0, anchor="x"),
            current_band=9,
            today=date(2026, 11, 1),
        )
        self.assertEqual(res.bucket, "0")
        self.assertEqual(res.decision, "STAY")
        self.assertEqual(res.next_band, 9)
        self.assertEqual(res.next_seq, 2)
        self.assertEqual(res.next_carry.window, "0")

    def test_two_of_three_up_and_daily_move_cap(self):
        day1 = date(2026, 11, 1)
        r1 = evaluate_progression(_make_outcome(4, 0, 1, anchor="u"), current_band=8, today=day1)
        self.assertEqual(r1.decision, "STAY")
        self.assertEqual(r1.next_carry.window, "1")

        # 2nd Clear on day 1 -> UP to Band 9.1
        r2 = evaluate_progression(_make_outcome(5, 0, 0, anchor="u"), current_band=8, today=day1, carry_override=r1.next_carry)
        self.assertEqual(r2.decision, "UP")
        self.assertEqual(r2.next_band, 9)
        self.assertEqual(r2.next_seq, 1)
        self.assertEqual(r2.next_carry.window, "")

        # Two more Clears on the SAME day -> deferred by max 1 move/day rule!
        r3 = evaluate_progression(_make_outcome(5, 0, 0, anchor="u"), current_band=9, today=day1, carry_override=r2.next_carry)
        r4 = evaluate_progression(_make_outcome(4, 1, 0, anchor="u"), current_band=9, today=day1, carry_override=r3.next_carry)
        self.assertEqual(r4.decision, "STAY")
        self.assertEqual(r4.next_band, 9)
        self.assertIn("daily_move_cap_deferred", r4.flags)

        # Next day, another Clear -> UP executes immediately
        day2 = date(2026, 11, 2)
        r5 = evaluate_progression(_make_outcome(4, 0, 1, anchor="u"), current_band=9, today=day2, carry_override=r4.next_carry)
        self.assertEqual(r5.decision, "UP")
        self.assertEqual(r5.next_band, 10)

    def test_two_consecutive_downs_triggers_teacher_hold_and_clear_resumes(self):
        c = CarryState.initial()
        # 1st down: Band 9 -> Band 8
        r1 = evaluate_progression(_make_outcome(1, 1, 3, anchor="x"), current_band=9, today="2026-11-01", carry_override=c)
        r2 = evaluate_progression(_make_outcome(1, 1, 3, anchor="x"), current_band=9, today="2026-11-02", carry_override=r1.next_carry)
        self.assertEqual(r2.decision, "DOWN")
        self.assertEqual(r2.next_band, 8)
        self.assertEqual(r2.next_carry.downs, 1)
        self.assertFalse(r2.held)

        # 2nd consecutive down: Band 8 -> Band 7 + HOLD
        r3 = evaluate_progression(_make_outcome(2, 1, 2, anchor="x"), current_band=8, today="2026-11-03", carry_override=r2.next_carry)
        r4 = evaluate_progression(_make_outcome(1, 0, 4, anchor="x"), current_band=8, today="2026-11-04", carry_override=r3.next_carry)
        self.assertEqual(r4.decision, "HOLD")
        self.assertEqual(r4.next_band, 7)
        self.assertTrue(r4.held)
        self.assertEqual(r4.next_carry.hold, "2d")
        self.assertIn("teacher_hold_two_downs", r4.flags)

        # While held, further lessons stay HOLD
        r5 = evaluate_progression(_make_outcome(5, 0, 0, anchor="u"), current_band=7, today="2026-11-05", carry_override=r4.next_carry)
        self.assertEqual(r5.decision, "HOLD")
        self.assertEqual(r5.next_band, 7)

        # Teacher clears hold -> student resumes cleanly
        cleared = r4.next_carry.clear_hold()
        r6 = evaluate_progression(_make_outcome(5, 0, 0, anchor="u"), current_band=7, today="2026-11-06", carry_override=cleared)
        self.assertEqual(r6.decision, "STAY")
        self.assertEqual(r6.next_carry.window, "1")
        self.assertEqual(r6.next_carry.downs, 0)

    def test_copy_paste_habit_and_recognition_gap_flags(self):
        # Single-session yc >= 3 holds at 'm' (never promotes or demotes) + flags teacher
        r_yc = evaluate_progression(_make_outcome(5, 0, 0, yc=3, anchor="u"), current_band=10)
        self.assertEqual(r_yc.bucket, "m")
        self.assertEqual(r_yc.decision, "STAY")
        self.assertIn("copy_paste_habit", r_yc.flags)

        # Two consecutive sessions with yc=2 also raises orthogonal copy_paste_habit
        r_yc1 = evaluate_progression(_make_outcome(4, 1, 0, yc=2, anchor="u"), current_band=10)
        self.assertNotIn("copy_paste_habit", r_yc1.flags)
        r_yc2 = evaluate_progression(_make_outcome(4, 1, 0, yc=2, anchor="u"), current_band=10, carry_override=r_yc1.next_carry)
        self.assertIn("copy_paste_habit", r_yc2.flags)
        self.assertEqual(r_yc2.decision, "UP")  # yc=2 does not distort band move

        # High x + high wc across 2 consecutive lessons raises recognition_vs_writing_gap
        r_wc1 = evaluate_progression(_make_outcome(1, 1, 3, wc=2, anchor="x"), current_band=8, today="2026-11-01")
        self.assertNotIn("recognition_vs_writing_gap", r_wc1.flags)
        r_wc2 = evaluate_progression(
            _make_outcome(2, 1, 2, wc=2, anchor="u"),
            current_band=8,
            today="2026-11-02",
            carry_override=r_wc1.next_carry,
        )
        self.assertIn("recognition_vs_writing_gap", r_wc2.flags)

    def test_stopped_lesson_leaves_window_untouched(self):
        c = CarryState(seq=3, window="10", downs=0, m_streak=1)
        res = evaluate_progression(
            _make_outcome(1, 0, 1, anchor="u", stopped=True),
            current_band=9,
            carry_override=c,
        )
        self.assertIsNone(res.bucket)
        self.assertEqual(res.decision, "STAY")
        self.assertEqual(res.next_band, 9)
        self.assertEqual(res.next_seq, 3)
        self.assertEqual(res.next_carry.window, "10")
        self.assertIn("stopped_incomplete", res.flags)

    def test_v5_signed_ticket_end_to_end_into_progression(self):
        signer = TokenSigner(secret="e2e-test-secret")
        engine = LessonEngine.from_file(LESSON_PATH, SemanticGrader("local"), signer)

        # Complete a lesson with Q1 guided ('g'), Q2-Q5 unaided ('u') -> 4u + 1g -> Clear ('1')
        r = engine.start()
        r = engine.step(r["state_token"], "read")
        # Q1 Try 1 off-target -> Try 2 correct ('g')
        r = engine.step(r["state_token"], "Local news shared a bar chart.")
        r = engine.step(
            r["state_token"],
            "They recommend spending $4 million to install permanent cameras across six corridors, citing a 42% drop in crashes from 12 to 7.",
        )
        # Q2-Q5 unaided
        r = engine.step(
            r["state_token"],
            "Utility crews closed two lanes to replace a water main, which diverted a third of commuters and cut traffic volume by 34%.",
        )
        r = engine.step(
            r["state_token"],
            "With 34% fewer cars on Mercer Avenue, raw crash totals could drop just from less traffic rather than safer driving.",
        )
        r = engine.step(
            r["state_token"],
            "August was an unusual thunderstorm spike far above the 7.5 monthly average, so September's seven crashes were normal.",
        )
        r = engine.step(
            r["state_token"],
            "Measure crash rates per mile over multiple normal months and compare Mercer Avenue to a comparable control street with no cameras.",
        )
        self.assertEqual(r["phase"], "DONE")
        fields = signer.verify_ticket(r["ticket"])
        self.assertEqual(fields["version"], "v5")
        self.assertEqual(fields["an"], "g")
        self.assertEqual(fields["items"], "guuuu")

        outcome = LessonOutcome.from_ticket_fields(fields)
        prog = evaluate_progression(outcome, current_band=10, today="2026-11-26")
        self.assertEqual(prog.bucket, "1")
        self.assertEqual(prog.decision, "STAY")
        self.assertEqual(prog.next_carry.window, "1")

        # Legacy v4 ticket is rejected unambiguously
        with self.assertRaises(ValueError):
            LessonOutcome.from_ticket_fields({**fields, "version": "v4", "an": "0"})


class TestMultiPersonaSimulator(unittest.TestCase):
    def test_all_personas_zero_whipsaws_and_expected_outcomes(self):
        reports = {rep.persona.name: rep for rep in (run_persona(s) for s in default_personas())}

        # Universal invariant: zero whipsawing across every persona
        for name, rep in reports.items():
            self.assertEqual(rep.whipsaws, 0, f"Unexpected whipsaw in {name}")

        # Persona-specific checks
        self.assertGreaterEqual(reports["Fast Climber"].final_band, 10)
        self.assertIn("daily_move_cap_deferred", reports["Fast Climber"].all_flags)

        self.assertEqual(reports["ZPD Steady Grower"].down_moves, 0)
        self.assertEqual(reports["ZPD Steady Grower"].final_band, 9)

        self.assertEqual(reports["Bad-Day Recoverer"].down_moves, 0)
        self.assertEqual(reports["Bad-Day Recoverer"].final_band, 9)

        self.assertEqual(reports["Overplaced Struggler"].final_band, 6)
        self.assertIn("teacher_hold_two_downs", reports["Overplaced Struggler"].all_flags)
        self.assertTrue(reports["Overplaced Struggler"].final_carry.hold == "2d")

        # Anchor Tie-Breaker: first 2 lessons stay ('m'), next 2 tip to Frustration ('0') -> DOWN to 7
        self.assertEqual(reports["Anchor Tie-Breaker"].final_band, 7)
        self.assertEqual([s.result.bucket for s in reports["Anchor Tie-Breaker"].history], ["m", "m", "0", "0"])

        self.assertEqual(reports["Capable Copy-Paster"].final_band, 8)
        self.assertEqual(reports["Capable Copy-Paster"].up_moves, 0)
        self.assertEqual(reports["Capable Copy-Paster"].down_moves, 0)
        self.assertIn("copy_paste_habit", reports["Capable Copy-Paster"].all_flags)

        self.assertIn("recognition_vs_writing_gap", reports["Recognition-vs-Writing"].all_flags)

        self.assertEqual(reports["Rung-Exhausted Plateau"].final_band, 8)
        self.assertIn("teacher_hold_rung_exhausted", reports["Rung-Exhausted Plateau"].all_flags)
        self.assertEqual(reports["Rung-Exhausted Plateau"].final_carry.hold, "rx")

        self.assertEqual(reports["Whipsaw Oscillator"].up_moves, 0)
        self.assertEqual(reports["Whipsaw Oscillator"].down_moves, 0)
        self.assertIn("teacher_hold_rung_exhausted", reports["Whipsaw Oscillator"].all_flags)

        # Report formatter runs cleanly
        rendered = format_report(list(reports.values()))
        self.assertIn("Fast Climber", rendered)


if __name__ == "__main__":
    unittest.main()
