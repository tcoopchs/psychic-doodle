#!/usr/bin/env python3
"""Instant $0 unit tests for tools/source_ranker.py and source license display.

Run:
    python3 -m unittest tests/test_source_ranker.py -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.engine import format_source_notice
from tools.lesson_factory import LLMClient
from tools.source_ranker import (
    append_rank_cache,
    build_wave_manifest,
    format_coverage_matrix,
    load_candidate_records,
    load_rank_cache,
    normalize_display_text,
    normalize_ranking_result,
    normalize_title,
    rank_candidate,
    screen_candidate,
    slice_paragraphs_into_parts,
)


def _sample_paragraphs() -> str:
    paras = [
        (
            "Tide gauges track small shifts in water height along the Atlantic coast every single hour. "
            "Inside a metal well, a sensor measures how far the harbor surface rises or drops from a fixed brass bolt. "
            "Harbor pilots once checked painted wooden boards by hand, yet modern stations beam live numbers to shore. "
            "Even a calm afternoon hides subtle pulses from distant winds, ocean currents, and the pull of the moon."
        ),
        (
            "When winter storms sweep north across shallow bays, strong gusts pile seawater against low piers and marsh grass. "
            "High tide alone rarely floods main streets, but a steady onshore wind adds several extra feet in just two hours. "
            "Local crews watch pressure drops carefully because low air weight lets the sea bulge upward even before rain arrives. "
            "Neighbors move parked cars onto hills whenever both spring tides and coastal gales line up on the same night."
        ),
        (
            "Scientists compare recent station charts against century-old benchmark lines carved deep into granite seawalls. "
            "Comparing decades of daily curves strips away brief squalls so long-term patterns stand out cleanly on a graph. "
            "Warming water expands slightly in volume, and melting glaciers send fresh runoff into every ocean basin on Earth. "
            "Meanwhile, muddy deltas slowly compact beneath heavy neighborhoods, making local land sink faster than nearby bedrock."
        ),
        (
            "Town planners use those careful records to decide where to place flood gates, raised roadways, and backup pumps. "
            "Concrete walls block waves quickly, though trapped rainwater behind a wall still needs wide pipes to drain out safely. "
            "Many coastal parks now restore salt marshes and living oyster reefs that absorb wave punch before it hits dry ground. "
            "Mixing natural buffers with smart storm drains cuts repair bills while keeping shellfish beds healthy for fishing boats."
        ),
        (
            "High school volunteers in several bay towns help map sunny-day puddles on King Tide mornings each autumn. "
            "Equipped with phones and yardsticks, students photograph wet intersections and mark which storm grates back up first. "
            "City engineers review those neighborhood photos alongside official gauge curves to spot hidden drainage bottlenecks. "
            "Working together turns abstract ocean numbers into clear street maps that residents can actually read and trust."
        ),
        (
            "Over the next twenty years, coastal archives will matter even more as bridges and power stations come due for renewal. "
            "Builders rarely design a major road for last year's weather; they build for the water levels expected fifty summers ahead. "
            "Clear public records let taxpayers judge whether a costly project solves a real risk or merely shifts trouble next door. "
            "In that way, a quiet metal tube beside a ferry dock guides some of the biggest choices a harbor city makes."
        ),
    ]
    return "\n\n".join(paras)


class TestSourceRanker(unittest.TestCase):
    def test_slice_paragraphs_preserves_every_character_verbatim(self):
        raw = _sample_paragraphs()
        parts = slice_paragraphs_into_parts(raw, num_parts=3)
        self.assertEqual(list(parts.keys()), ["part_1", "part_2", "part_3"])
        rejoined = "\n\n".join(parts[k] for k in ("part_1", "part_2", "part_3"))
        self.assertEqual(rejoined, raw)

    def test_screen_candidate_requires_legal_notice_and_preserves_prose(self):
        raw_text = _sample_paragraphs()
        # Missing license -> rejected cleanly
        bad, errs = screen_candidate({
            "title": "Missing License Passage",
            "attribution": "NOAA Ocean Service (2024).",
            "source_url": "https://oceanservice.noaa.gov/example",
            "raw_text": raw_text,
        })
        self.assertIsNone(bad)
        self.assertTrue(any("license" in e.lower() for e in errs))

        # Complete legal metadata + CC-BY / PD translation -> accepted verbatim
        good, errs = screen_candidate({
            "title": "Tide Gauges Along the Shore",
            "attribution": "NOAA Ocean Service. 'Tide Gauges Along the Shore' (2024).",
            "source_url": "https://oceanservice.noaa.gov/example",
            "license": "Public Domain (U.S. Government Work)",
            "raw_text": raw_text,
        })
        self.assertEqual(errs, [])
        self.assertIsNotNone(good)
        assert good is not None
        self.assertTrue(len(good.matching_bands) >= 1)
        rejoined = "\n\n".join(good.passage[k] for k in sorted(good.passage.keys()))
        self.assertEqual(rejoined, raw_text)

    def test_screen_and_mock_rank_human_pilot_sources_and_spoiler_penalty(self):
        pilot_path = REPO_ROOT / "tools" / "human_pilot_sources.json"
        records = load_candidate_records([pilot_path])
        self.assertEqual(len(records), 4)

        client = LLMClient("mock")
        ranked = []
        for rec in records:
            cand, errs = screen_candidate(rec)
            self.assertEqual(errs, [], f"{rec['title']} failed screen: {errs}")
            assert cand is not None
            entry, _, _ = rank_candidate(cand, client)
            # Verbatim passage unchanged
            self.assertEqual(entry["passage"], rec["passage"])
            ranked.append(entry)

        magi = next(e for e in ranked if "Magi" in e["title"])
        douglass = next(e for e in ranked if "Baltimore" in e["title"])
        self.assertTrue(magi["has_spoiler_cliffhanger"])
        self.assertFalse(douglass["has_spoiler_cliffhanger"])
        self.assertGreater(douglass["composite_score"], magi["composite_score"])

    def test_normalize_clamps_band_to_valid_matching_bands(self):
        pilot_path = REPO_ROOT / "tools" / "human_pilot_sources.json"
        douglass_rec = next(r for r in load_candidate_records([pilot_path]) if "Baltimore" in r["title"])
        cand, errs = screen_candidate(douglass_rec)
        self.assertEqual(errs, [])
        assert cand is not None
        # Even if LLM suggests Band 3 (impossible for 848w Douglass), Python clamps to valid band
        norm = normalize_ranking_result(
            cand,
            {
                "keep": True,
                "scores": {"engagement": 5, "self_contained": 5, "register_fit": 5, "skill_fit": 5},
                "recommended_band": 3,
                "recommended_skills": ["main_idea", "craft_and_perspective"],
                "genre": "memoir",
                "skill_focus": "Synthesize Douglass's argument across all 3 parts.",
            },
        )
        self.assertIn(norm["recommended_band"], cand.matching_bands)

    def test_cache_round_trip_and_wave_manifest_export(self):
        pilot_path = REPO_ROOT / "tools" / "human_pilot_sources.json"
        client = LLMClient("mock")
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "ranked.jsonl"
            lock = threading.Lock()
            for rec in load_candidate_records([pilot_path]):
                cand, errs = screen_candidate(rec)
                self.assertEqual(errs, [])
                assert cand is not None
                entry, _, _ = rank_candidate(cand, client)
                append_rank_cache(cache_path, entry, lock)

            loaded = load_rank_cache(cache_path)
            self.assertEqual(len(loaded), 4)

            manifest, counts = build_wave_manifest(list(loaded.values()), wave=1, bands=tuple(range(3, 13)))
            self.assertEqual(len(manifest["sources"]), 4)
            matrix = format_coverage_matrix(counts, bands=tuple(range(3, 13)), target_per_cell=1)
            self.assertIn("Total filled: 4/60", matrix)
            for src in manifest["sources"]:
                self.assertTrue(src["attribution"])
                self.assertTrue(src["license"])
                self.assertTrue(src["source_url"].startswith("https://"))

    def test_locked_wave1_exports_disjoint_rung2_slots(self):
        from coach.catalog import parse_rung_seq

        raw = _sample_paragraphs()
        parts = slice_paragraphs_into_parts(raw, num_parts=3)
        entry_w1 = {
            "candidate_id": "cid_w1",
            "title": "Wave One Passage",
            "attribution": "NOAA Ocean Service (2024).",
            "source_url": "https://oceanservice.noaa.gov/w1",
            "license": "Public Domain (U.S. Government Work)",
            "genre": "science",
            "author_key": "noaa",
            "matching_bands": [7],
            "recommended_band": 7,
            "recommended_skills": ["vocab"],
            "keep": True,
            "composite_score": 4.6,
            "skill_focus": "Context clues.",
            "passage": parts,
        }
        entry_w2 = {
            **entry_w1,
            "candidate_id": "cid_w2",
            "title": "Wave Two Passage",
            "source_url": "https://oceanservice.noaa.gov/w2",
            "author_key": "nasa",
            "composite_score": 4.4,
        }
        m1, _ = build_wave_manifest([entry_w1, entry_w2], wave=1, bands=(7,))
        self.assertEqual(len(m1["sources"]), 1)
        self.assertEqual(m1["sources"][0]["title"], "Wave One Passage")

        m2, counts2 = build_wave_manifest(
            [entry_w1, entry_w2],
            wave=2,
            bands=(7,),
            locked_wave1_sources=m1["sources"],
        )
        self.assertEqual(len(m2["sources"]), 1)
        s2 = m2["sources"][0]
        self.assertEqual(s2["title"], "Wave Two Passage")
        self.assertEqual(s2["band_label"], "Band 7.2")
        self.assertEqual(s2["lesson_id"], "vocab_band_7_2_0107")
        self.assertEqual(parse_rung_seq(s2["lesson_id"]), 7)
        self.assertEqual(counts2[(7, "vocab")], 1)

    def test_format_source_notice_displays_cc_license_without_duplicating_pd(self):
        cc_notice = format_source_notice({
            "attribution": "Smith, A. 'How Coral Reefs Heal.' Frontiers for Young Minds (2023).",
            "license": "CC BY 4.0",
        })
        self.assertIn("License: CC BY 4.0", cc_notice)

        pd_notice = format_source_notice({
            "attribution": "Douglass, Frederick (1845). Wikisource, public domain in the United States.",
            "license": "Public Domain (U.S.)",
        })
        self.assertNotIn("License:", pd_notice)

    def test_title_and_display_text_normalization(self):
        self.assertEqual(
            normalize_title("MEASURING BRAIN WAVES IN THE CLASSROOM"),
            "Measuring Brain Waves in the Classroom",
        )
        self.assertEqual(
            normalize_title("CEREBRAL VISUAL IMPAIRMENT: WHEN THE EYES CAN SEE"),
            "Cerebral Visual Impairment: When the Eyes Can See",
        )
        self.assertEqual(
            normalize_title("NASA AND GPS SIGNALS IN BOOK IX"),
            "NASA and GPS Signals in Book IX",
        )
        # Normal mixed-case titles stay untouched
        self.assertEqual(normalize_title("What Is a Supernova?"), "What Is a Supernova?")
        # Display text hygiene fixes NBSP, soft hyphen, non-breaking hyphen, double spaces without changing words
        raw = "Low\u2011density\u00a0cities   need\u00ad shade.\n\nPart\u202f2 explains  why."
        self.assertEqual(normalize_display_text(raw), "Low-density cities need shade.\n\nPart 2 explains why.")


if __name__ == "__main__":
    unittest.main()
