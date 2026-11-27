#!/usr/bin/env python3
"""Instant $0 unit tests for tools/source_harvester.py parsers & verbatim invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.source_harvester import (
    extract_clean_paragraphs_from_html,
    filter_prose_paragraphs,
    harvest_pilot_sources,
    window_paragraphs_to_target,
)


class TestSourceHarvester(unittest.TestCase):
    def test_html_extractor_skips_nested_chrome_and_keeps_verbatim_prose(self):
        doc = """
        <html><head><title>Ignored Title</title></head><body>
          <div class="usa-banner"><div><p>An official website of the United States government. Here's how you know.</p></div></div>
          <main>
            <h1>What Causes Tides?</h1>
            <div class="content">
              <p>Tides are the rise and fall of sea levels caused by the combined gravitational forces exerted by the Moon and the Sun.</p>
              <figcaption><p>Image credit: NASA Goddard.</p></figcaption>
              <p>As Earth rotates each day, coastal harbors pass through two high tidal bulges and two low troughs.</p>
            </div>
          </main>
          <footer><p>All rights reserved. Cookie policy.</p></footer>
        </body></html>
        """
        title, paras = extract_clean_paragraphs_from_html(doc)
        self.assertEqual(title, "What Causes Tides?")
        prose = filter_prose_paragraphs(paras, min_words=10)
        self.assertEqual(len(prose), 2)
        self.assertIn("gravitational forces", prose[0])
        self.assertIn("coastal harbors", prose[1])

    def test_window_paragraphs_never_alters_text(self):
        paras = [f"Paragraph {i} contains twenty-two clear, concrete words about ocean currents, wind patterns, and coastal harbors." for i in range(12)]
        win = window_paragraphs_to_target(paras, min_words=80, target_words=110, max_words=150)
        self.assertIsNotNone(win)
        assert win is not None
        text, next_idx = win
        self.assertEqual(text, "\n\n".join(paras[:next_idx]))

    def test_harvest_pilot_sources_returns_valid_verbatim_records(self):
        items = harvest_pilot_sources()
        self.assertEqual(len(items), 4)
        for it in items:
            self.assertTrue(it["license"])
            self.assertTrue(it["source_url"].startswith("https://"))


if __name__ == "__main__":
    unittest.main()
