#!/usr/bin/env python3
"""Unit tests for Stage 2 quality linters, shared skill guides, and human-text-only lesson factory.

Run:
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.engine import LessonEngine, TokenSigner
from coach.grader import SemanticGrader
from coach.schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    compute_readability,
    find_ungrounded_visual_refs,
    load_skill_guides,
    resolve_skill_guide,
    suggest_matching_bands,
    validate_source_passage,
    validate_v5_lesson,
)
from unittest import mock
from tools.lesson_factory import (
    JUDGE_SYSTEM_PROMPT,
    LLMClient,
    LLMResponse,
    PASS_B_SYSTEM_PROMPT,
    RUNPOD_SETUP_GUIDE,
    _align_clue_to_verbatim_passage,
    assemble_v5_lesson,
    generate_single_lesson,
    load_skill_exemplars,
    run_batch,
    screen_sources,
    strip_thinking_and_extract_json,
)

HUMAN_PILOT_PATH = REPO_ROOT / "tools" / "human_pilot_sources.json"
VOCAB_LESSON_PATH = REPO_ROOT / "lessons" / "vocab_band_4_1_0001.json"


class TestStage2QualityLintersAndSharedGuides(unittest.TestCase):
    def setUp(self):
        self.base_lesson = json.loads(VOCAB_LESSON_PATH.read_text(encoding="utf-8"))

    def test_centralized_skill_guides_cover_all_six_canonical_skills(self):
        guides = load_skill_guides()
        self.assertEqual(set(guides.keys()), set(CANONICAL_SKILLS.keys()))
        for skill, g in guides.items():
            self.assertTrue(g.get("heading"), skill)
            self.assertTrue(g.get("summary"), skill)
            self.assertGreaterEqual(len(g.get("checks", [])), 3, skill)
            self.assertTrue(g.get("worked_example", {}).get("claim"), skill)

        # Lesson without inline skill_guide resolves cleanly in validator & engine
        lesson = copy.deepcopy(self.base_lesson)
        lesson.pop("skill_guide", None)
        resolved = resolve_skill_guide(lesson)
        self.assertEqual(resolved["heading"], guides["vocab"]["heading"])
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertTrue(rep.ok, rep.errors)

        signer = TokenSigner(secret="shared-guide-secret")
        engine = LessonEngine(lesson, SemanticGrader("local"), signer)
        start = engine.start()
        self.assertEqual(start["skill_guide"]["heading"], guides["vocab"]["heading"])

    def test_compute_readability_scales_from_simple_to_complex(self):
        simple = "The crew checks the rail. Bolts hold the track down. Cold iron can snap fast."
        complex_txt = (
            "Independent municipal auditors examining longitudinal infrastructure performance concluded that "
            "unadjusted administrative averages systematically obscure seasonal environmental fluctuations."
        )
        r_simple = compute_readability(simple)
        r_complex = compute_readability(complex_txt)
        self.assertLess(r_simple["fk_grade"], 5.0)
        self.assertGreater(r_complex["fk_grade"], 14.0)

    def test_source_screener_rejects_excessive_jargon_and_synthetic_attribution(self):
        dense_passage = {
            "part_1": (
                "Independent municipal auditors examining longitudinal meteorological telemetry systematically "
                "recalibrated multidimensional atmospheric dispersion coefficients across metropolitan corridors. "
            ) * 10,
            "part_2": (
                "Subsequent hydrological investigations corroborated substantial evapotranspiration differentials "
                "between impermeable infrastructural configurations and contiguous vegetative canopies. "
            ) * 10,
        }
        errs, _, r = validate_source_passage(
            dense_passage,
            target_grade=5,
            attribution="Original text drafted for test. No external work.",
            check_human_source=True,
        )
        joined = "\n".join(errs)
        self.assertGreater(r["fk_grade"], 14.0)
        self.assertIn("reject source rather than altering human text", joined)
        self.assertIn("Attribution looks synthetic", joined)
        self.assertEqual(suggest_matching_bands(300, 5.0), [3, 4, 5, 6])

    def test_strict_quality_catches_unbalanced_two_choices_and_same_correct_key(self):
        lesson = copy.deepcopy(self.base_lesson)
        for it in lesson["items"]:
            it["two_choices"]["correct_key"] = "A"
        lesson["items"][0]["two_choices"]["options"][1]["text"] = "Short wrong text."
        lesson["items"][0]["two_choices"]["options"][0]["text"] = (
            "A very long and excessively detailed explanation with way more words than the other option so students guess immediately."
        )
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertFalse(rep.ok)
        joined = "\n".join(rep.errors)
        self.assertIn("unbalanced", joined)
        self.assertIn("same two_choices.correct_key", joined)

    def test_strict_quality_catches_watch_for_leak_and_broken_core_idea_terms(self):
        lesson = copy.deepcopy(self.base_lesson)
        lesson["items"][0]["watch_for"] = lesson["items"][0]["grading"]["core_idea"]
        lesson["items"][0]["grading"]["key_concepts"] = [{"label": "wrong", "terms": ["zzzz_nomatch"]}]
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertFalse(rep.ok)
        joined = "\n".join(rep.errors)
        self.assertIn("watch_for overlaps", joined)
        self.assertIn("did not grade core_idea as 'correct'", joined)

    def test_ungrounded_visual_linter_catches_missing_figure_but_allows_grounded_refs(self):
        # Missing diagram/figure references are caught
        hits = find_ungrounded_visual_refs(
            "Active neurons produce small upticks (shown as triangles) in Figure 2.",
            "When neurons near the electrode are active, we see small upticks in the signals.",
        )
        self.assertIn("shown as triangles", hits)
        self.assertIn("Figure 2", hits)

        # Grounded visual mentions & rhetorical "illustration" are allowed
        self.assertEqual(
            find_ungrounded_visual_refs(
                "The report's illustration and the bar chart show twelve crashes before the pilot.",
                "Local news outlets shared the report's bar chart showing twelve crashes.",
            ),
            [],
        )

        # Strict quality validation fails on an item containing ungrounded visual refs
        lesson = copy.deepcopy(self.base_lesson)
        lesson["items"][0]["grading"]["core_idea"] += " (shown as triangles in Figure 1)."
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertFalse(rep.ok)
        self.assertIn("references visual/figure detail absent from passage", "\n".join(rep.errors))

    def test_strict_quality_catches_skipped_part_1_and_unshown_target_clue(self):
        lesson = copy.deepcopy(self.base_lesson)
        # Skip part_1 on q1 while referencing a clue from part_1
        lesson["items"][0]["show_part"] = "part_2"
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertFalse(rep.ok)
        joined = "\n".join(rep.errors)
        self.assertIn("skips 'part_1'", joined)
        self.assertIn("unshown earlier part", joined)


class _FlakyPassBMockClient(LLMClient):
    """Fails Pass B once (unbalanced two_choices) to verify item-only auto-repair without touching passage."""

    def __init__(self):
        super().__init__("mock")

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        resp = super().call_json(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            mock_context=mock_context,
        )
        ctx = mock_context or {}
        if ctx.get("stage") == "pass_b" and ctx.get("attempt") == 1:
            data = copy.deepcopy(resp.data)
            data["items"][0]["two_choices"]["options"][1]["text"] = "No."
            return LLMResponse(data=data, raw_text=json.dumps(data), tokens_in=50, tokens_out=50)
        return resp


class TestHumanTextLessonFactory(unittest.TestCase):
    def test_strip_thinking_and_extract_json_handles_think_tags_and_fences(self):
        raw = '<think>Let me verify clues.</think>\n```json\n{"ok": true, "n": 5}\n```'
        parsed = strip_thinking_and_extract_json(raw)
        self.assertEqual(parsed, {"ok": True, "n": 5})

    def test_human_pilot_manifest_passes_zero_cost_screening(self):
        manifest = json.loads(HUMAN_PILOT_PATH.read_text(encoding="utf-8"))
        sources = manifest["sources"]
        self.assertEqual(len(sources), 4)
        self.assertEqual(len({s["lesson_id"] for s in sources}), 4)
        self.assertEqual(len({s["skill"] for s in sources}), 4)
        for s in sources:
            self.assertIn(s["target_grade"], BAND_WORD_TARGETS)
            self.assertTrue(s.get("source_url"))
            self.assertTrue(s.get("attribution"))
        res = screen_sources(HUMAN_PILOT_PATH)
        self.assertEqual(res["passed"], 4)
        self.assertEqual(res["rejected"], 0)

    def test_factory_rejects_out_of_band_human_text_without_calling_llm(self):
        manifest = json.loads(HUMAN_PILOT_PATH.read_text(encoding="utf-8"))
        bad_source = copy.deepcopy(manifest["sources"][3])  # NASA Band 10 (FK ~10.8, 863w)
        bad_source["target_grade"] = 4  # Wrong band — must reject untouched!

        class _NeverCallClient(LLMClient):
            def call_json(self, *args, **kwargs):
                raise AssertionError("LLM must never be called for a rejected human source!")

        lesson, metrics = generate_single_lesson(
            bad_source,
            drafter=_NeverCallClient("mock"),
            judge=None,
            exemplars=load_skill_exemplars(),
        )
        self.assertIsNone(lesson)
        self.assertEqual(metrics.status, "rejected_source")
        self.assertEqual(metrics.pass_b_attempts, 0)

    def test_pass_b_auto_repair_preserves_verbatim_human_passage(self):
        manifest = json.loads(HUMAN_PILOT_PATH.read_text(encoding="utf-8"))
        src = manifest["sources"][0]
        original_passage = copy.deepcopy(src["passage"])

        lesson, metrics = generate_single_lesson(
            src,
            drafter=_FlakyPassBMockClient(),
            judge=LLMClient("mock"),
            exemplars=load_skill_exemplars(),
            max_repairs=2,
        )
        self.assertEqual(metrics.status, "passed", metrics.errors)
        self.assertEqual(metrics.pass_b_attempts, 2)
        self.assertTrue(metrics.judge_pass)
        assert lesson is not None
        # Verbatim integrity guarantee + centralized skill_guide (not duplicated inline)
        self.assertEqual(lesson["passage"], original_passage)
        self.assertNotIn("skill_guide", lesson)
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertTrue(rep.ok, rep.errors)

    def test_offline_4_lesson_human_batch_and_resume_and_engine_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pilot_human"
            drafter = LLMClient("mock")
            judge = LLMClient("mock")
            summary = run_batch(
                seeds_path=HUMAN_PILOT_PATH,
                out_dir=out_dir,
                drafter=drafter,
                judge=judge,
                concurrency=4,
                resume=True,
            )
            self.assertEqual(summary["passed"], 4)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(len(list(out_dir.glob("*.json"))), 4)

            summary2 = run_batch(
                seeds_path=HUMAN_PILOT_PATH,
                out_dir=out_dir,
                drafter=drafter,
                judge=judge,
                concurrency=2,
                resume=True,
            )
            self.assertEqual(summary2["total_attempted"], 0)
            self.assertEqual(summary2["skipped_existing"], 4)

            # Verify a generated lesson runs end-to-end inside LessonEngine with shared skill_guide
            first_file = sorted(out_dir.glob("*.json"))[0]
            signer = TokenSigner(secret="factory-test-secret")
            engine = LessonEngine.from_file(first_file, SemanticGrader("local"), signer)
            r = engine.start()
            self.assertTrue(r["skill_guide"]["heading"])
            r = engine.step(r["state_token"], "read")
            self.assertEqual(r["phase"], "ATTEMPT_1")
            data = json.loads(first_file.read_text(encoding="utf-8"))
            for item in data["items"]:
                r = engine.step(r["state_token"], item["grading"]["accept_ideas"][0])
            self.assertEqual(r["phase"], "DONE")
            fields = signer.verify_ticket(r["ticket"])
            self.assertEqual(fields["u"], "5")

    def test_unicode_hyphen_and_nbsp_alignment_preserves_verbatim_passage(self):
        manifest = json.loads(HUMAN_PILOT_PATH.read_text(encoding="utf-8"))
        nasa_src = manifest["sources"][3]
        original_passage = copy.deepcopy(nasa_src["passage"])

        # Model emitted U+2011 non-breaking hyphens and U+202F narrow no-break spaces
        clue_with_u2011 = (
            "It’s unlikely that urban planners can close the gap between the study’s "
            "worst\u2011performing city (Mogadishu, Somalia) and the best\u2011performing one "
            "(Charlotte, North Carolina)."
        )
        aligned = _align_clue_to_verbatim_passage(clue_with_u2011, nasa_src["passage"]["part_3"])
        self.assertIn(aligned, nasa_src["passage"]["part_3"])
        self.assertNotIn("\u2011", aligned)

        pass_b = {
            "learning_goal": "Evaluate green\u2011space evidence in Part\u202f3.",
            "skill_frame": "Match cooling\u2011gap claims to regional baselines.",
            "items": [
                {
                    "id": "q1",
                    "type": "short_answer",
                    "show_part": "part_3",
                    "prompt": "Why is Part\u202f3 skeptical of comparing worst\u2011performing and best\u2011performing cities?",
                    "watch_for": "Notice the 4.5\u202f°F and density\u2011gap contrast.",
                    "target_clue": clue_with_u2011,
                    "coaching_guidance": "Point back to regional benchmarks.",
                    "grading": {
                        "core_idea": "Comparing worst\u2011performing and best\u2011performing cities ignores climate.",
                        "accept_ideas": ["Cities differ in climate and density."],
                        "require_both_parts": False,
                        "key_concepts": [{"label": "mismatch", "terms": ["worst-performing", "climate"]}],
                        "true_off_target_examples": [{"terms": ["luxury"], "note": "Different point."}],
                        "not_required": ["Exact city populations"],
                        "confirm": "Right.",
                        "miss_explanation": "Focus on climate and density.",
                    },
                    "two_choices": {
                        "prompt": "Pick one.",
                        "options": [
                            {"key": "A", "text": "Climate and density differ."},
                            {"key": "B", "text": "Both cities have identical climates."},
                        ],
                        "correct_key": "A",
                        "why_right": "Matches text.",
                        "why_wrong": "Contradicts text.",
                    },
                }
            ],
        }
        lesson = assemble_v5_lesson(nasa_src, pass_b)
        self.assertEqual(lesson["passage"], original_passage)
        self.assertIn(lesson["items"][0]["target_clue"], original_passage["part_3"])
        self.assertNotIn("\u2011", lesson["meta"]["learning_goal"])
        self.assertNotIn("\u202f", lesson["meta"]["learning_goal"])
        self.assertNotIn("\u2011", lesson["items"][0]["grading"]["core_idea"])
        self.assertNotIn("\u202f", lesson["items"][0]["prompt"])
        # Hyphenated vs spaced compound matching in local heuristic grader
        from coach.grader import _grade_local_heuristic
        verdict, _, _, _ = _grade_local_heuristic(
            {
                "core_idea": "Low-density cities rely on cars.",
                "confirm": "Right.",
                "miss_explanation": "Check density.",
                "require_both_parts": False,
                "key_concepts": [{"label": "density", "terms": ["low density"]}],
            },
            "Low-density cities rely heavily on cars for daily commuting.",
            1,
        )
        self.assertEqual(verdict, "correct")

    def test_reasoning_model_empty_content_and_truncation_diagnostics(self):
        client = LLMClient("openai-compat", base_url="http://localhost:8000/v1", model="openai/gpt-oss-120b")

        empty_resp = {
            "choices": [{"message": {"content": None, "reasoning_content": "thinking..."}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 64},
        }
        with mock.patch("tools.lesson_factory._http_json", return_value=empty_resp):
            with self.assertRaisesRegex(RuntimeError, "Empty message.content.*finish_reason='length'"):
                client.call_json("Return JSON.", "Return ok.", max_tokens=64)

        trunc_resp = {
            "choices": [{"message": {"content": '{"learning_goal": "incomplete'}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 4200},
        }
        with mock.patch("tools.lesson_factory._http_json", return_value=trunc_resp):
            with self.assertRaisesRegex(RuntimeError, "Output truncated at max_tokens=4200"):
                client.call_json("Return JSON.", "Build lesson.", max_tokens=4200)

        captured_max_tokens: list[int] = []

        def _fake_call_json(sys_p, user_p, *, temperature=None, max_tokens=None, mock_context=None):
            captured_max_tokens.append(int(max_tokens or 0))
            return LLMResponse(data={"ok": True, "ping": "pong"}, raw_text='{"ok": true}', latency_ms=10)

        with mock.patch("tools.lesson_factory._http_json", return_value={"data": [{"id": "openai/gpt-oss-120b"}]}), \
             mock.patch.object(client, "call_json", side_effect=_fake_call_json):
            ok, _ = client.health_check()
            self.assertTrue(ok)
            self.assertGreaterEqual(captured_max_tokens[0], 512)

    def test_sentence_skip_clue_alignment_and_deterministic_ab_key_mix(self):
        manifest = json.loads(HUMAN_PILOT_PATH.read_text(encoding="utf-8"))
        london_src = manifest["sources"][1]
        part3 = london_src["passage"]["part_3"]

        # Two verbatim sentences with one intervening sentence omitted (and capital H + U+2011)
        joined_clue = "He was without imagination. Fifty degrees below zero meant eighty\u2011odd degrees of frost."
        aligned = _align_clue_to_verbatim_passage(joined_clue, part3)
        self.assertIn(" ... ", aligned)
        for seg in [s.strip() for s in aligned.split("...") if s.strip()]:
            self.assertIn(seg, part3)

        # Fabricated/paraphrased sentence must NOT be silently accepted
        fake_clue = "He was without imagination. The cold terrified him deeply."
        self.assertEqual(_align_clue_to_verbatim_passage(fake_clue, part3), fake_clue)

        # All-A two_choices keys get deterministically mixed on items 2 & 4 with texts & rationale swapped
        mock_pass_b = LLMClient("mock").call_json(
            "",
            "",
            mock_context={
                "stage": "pass_b",
                "source": london_src,
                "spec": BAND_WORD_TARGETS[london_src["target_grade"]],
                "attempt": 1,
            },
        ).data
        for it in mock_pass_b["items"]:
            tc = it["two_choices"]
            if tc["correct_key"] == "B":
                tc["options"][0]["text"], tc["options"][1]["text"] = tc["options"][1]["text"], tc["options"][0]["text"]
                tc["correct_key"] = "A"
            tc["why_right"] = "Choice A stays anchored to the passage."
            tc["why_wrong"] = "Choice B contradicts the passage."

        orig_q2_right = mock_pass_b["items"][1]["two_choices"]["options"][0]["text"]
        lesson = assemble_v5_lesson(london_src, mock_pass_b)
        keys = [it["two_choices"]["correct_key"] for it in lesson["items"]]
        self.assertEqual(keys, ["A", "B", "A", "B", "A"])
        self.assertEqual(lesson["items"][1]["two_choices"]["options"][1]["text"], orig_q2_right)
        self.assertIn("Choice B", lesson["items"][1]["two_choices"]["why_right"])
        self.assertIn("Choice A", lesson["items"][1]["two_choices"]["why_wrong"])
        rep = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
        self.assertTrue(rep.ok, rep.errors)

    def test_prompts_enforce_excerpt_boundary_and_runpod_guide_present(self):
        self.assertIn("EXCERPT-BOUNDARY RULE", PASS_B_SYSTEM_PROMPT)
        self.assertIn("ANCHORED CRAFT STEMS", PASS_B_SYSTEM_PROMPT)
        self.assertIn("outside plot spoilers", JUDGE_SYSTEM_PROMPT)
        self.assertIn("anchor the target effect", JUDGE_SYSTEM_PROMPT)
        self.assertIn("openai/gpt-oss-120b", RUNPOD_SETUP_GUIDE)
        self.assertIn("--enable-prefix-caching", RUNPOD_SETUP_GUIDE)
        self.assertIn("--reasoning-parser openai_gptoss", RUNPOD_SETUP_GUIDE)
        self.assertIn("human_pilot_sources.json", RUNPOD_SETUP_GUIDE)
        self.assertIn("TERMINATE", RUNPOD_SETUP_GUIDE)


from tools.polish_lessons import (
    SKILL_RUBRICS,
    apply_changes_to_lesson,
    build_system_prompt,
    discover_target_lessons,
    polish_one_lesson,
    write_report,
)


class TestSkillPolishTool(unittest.TestCase):
    def test_system_prompts_cover_all_six_canonical_skills(self):
        self.assertEqual(set(SKILL_RUBRICS.keys()), set(CANONICAL_SKILLS.keys()))
        for skill in CANONICAL_SKILLS:
            prompt = build_system_prompt(skill)
            self.assertIn("CRITICAL COUPLED-FIELD RULES", prompt)
            self.assertIn("NEVER reference figures, diagrams", prompt)

    def test_discover_target_lessons_filters_by_skill_band_and_excludes_legacy(self):
        arg_lessons = discover_target_lessons(skills=["argument_evidence"])
        self.assertEqual(len(arg_lessons), 18)  # 9 bands x 2 rungs (excludes _demo)
        self.assertTrue(all("_demo" not in p.stem for p in arg_lessons))

        arg_with_legacy = discover_target_lessons(skills=["argument_evidence"], include_legacy=True)
        self.assertEqual(len(arg_with_legacy), 19)

        band10_inf = discover_target_lessons(skills=["inference"], bands={10})
        self.assertEqual(len(band10_inf), 2)

        explicit = discover_target_lessons(lesson_ids=["inference_band_8_1_0105"])
        self.assertEqual([p.stem for p in explicit], ["inference_band_8_1_0105"])

    def test_apply_changes_preserves_untouched_items_passage_and_meta(self):
        original = json.loads(VOCAB_LESSON_PATH.read_text(encoding="utf-8"))
        q2_mod = copy.deepcopy(original["items"][1])
        q2_mod["prompt"] = q2_mod["prompt"] + " Explain using context clues."
        updated, applied = apply_changes_to_lesson(
            original,
            [{"id": "q2", "reason": "Test selective update", "item": q2_mod}],
        )
        self.assertEqual(len(applied), 1)
        self.assertEqual(updated["passage"], original["passage"])
        self.assertEqual(updated["meta"], original["meta"])
        self.assertEqual(updated["items"][0], original["items"][0])
        self.assertEqual(updated["items"][2:], original["items"][2:])
        self.assertIn("Explain using context clues.", updated["items"][1]["prompt"])

    def test_polish_one_lesson_mock_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            rec = polish_one_lesson(VOCAB_LESSON_PATH, LLMClient("mock"), out_dir)
            self.assertTrue(rec["ok"], rec.get("errors"))
            self.assertEqual(rec["changed_count"], 0)
            self.assertTrue((out_dir / f"{rec['lesson_id']}.json").is_file())
            report_path = write_report([rec], out_dir, "mock:mock", "Word Meaning in Context")
            self.assertTrue(report_path.is_file())
            self.assertIn("Selective Skill Polish Report", report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
