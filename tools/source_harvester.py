#!/usr/bin/env python3
"""Zero-dependency, legally vetted verbatim human-text harvester for psychic-doodle.

CORE RULES (STRICT):
  - 100% Verbatim Human Prose Only: NEVER edits, paraphrases, or simplifies
    a single word of any harvested text. Only strips surrounding web chrome
    (navbars, footers, image captions, footnote brackets) and groups whole
    paragraphs into balanced parts.
  - Full Legal Attribution & License Notices Required: Every harvested record
    carries `title`, `attribution`, `source_url`, and `license`.

Supported verified open connectors:
  - pilot           : Vetted passages from tools/human_pilot_sources.json
  - nasa_spaceplace : NASA Space Place (Public Domain U.S. Gov) — hi-lo Bands 3-6 science
  - noaa_facts      : NOAA Ocean Service Facts (Public Domain U.S. Gov) — Bands 4-8 science
  - nasa_science    : NASA Science WP REST API (Public Domain U.S. Gov) — Bands 7-12 science
  - pmc_fym         : Frontiers for Young Minds via NCBI PMC OA (CC BY 4.0) — Bands 5-9 science
  - wikisource      : Wikisource MediaWiki API (Public Domain U.S.) — classic PD translations,
                      memoirs, journalism, speeches, and short fiction across Bands 4-12

Examples:
  # Harvest initial pool across all connectors into staging/harvested_candidates.json
  python3 tools/source_harvester.py --out staging/harvested_candidates.json

  # Then screen & rank with xAI (grok-4.3)
  python3 tools/source_ranker.py --candidates staging/harvested_candidates.json --screen-only
  python3 tools/source_ranker.py --candidates staging/harvested_candidates.json --cache staging/ranked_sources.jsonl --backend xai
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.schema import BAND_WORD_TARGETS, compute_readability, count_words, suggest_matching_bands
from tools.source_ranker import (
    normalize_display_text,
    normalize_title,
    screen_candidate,
    slice_paragraphs_into_parts,
)

USER_AGENT = "psychic-doodle/1.0 (https://github.com/psychic-doodle; K-12 non-commercial educational reading tool)"

# Editorial denylist of source URLs explicitly rejected during review
EXCLUDED_SOURCE_URLS: set[str] = {
    "https://doi.org/10.3389/frym.2024.1178387",  # Body Image During Puberty
}


def _http_get_text(url: str, *, timeout: int = 20, retries: int = 2) -> str:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 and attempt < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.6)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _http_get_json(url: str, *, timeout: int = 20) -> Any:
    return json.loads(_http_get_text(url, timeout=timeout))


class _ParagraphHTMLParser(HTMLParser):
    """Extract clean text of <p> elements while reliably skipping nav/header/footer/caption subtrees."""

    VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    SKIP_TAGS = {"script", "style", "nav", "header", "footer", "figcaption", "aside", "form", "noscript", "sup", "table"}
    SKIP_CLASS_TOKENS = (
        "usa-banner",
        "caption",
        "credit",
        "sidebar",
        "site-footer",
        "navbar",
        "breadcrumb",
        "related",
        "callout-box",
        "modal",
        "site-alert",
        "ws-noexport",
        "noprint",
        "prp-page-qualityheader",
        "headertemplate",
        "footertemplate",
        "reference",
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # Stack of (tag_name, started_skip) for every open non-void tag
        self._stack: list[tuple[str, bool]] = []
        self._skip_count = 0
        self._in_p = False
        self._in_h1 = False
        self._buf: list[str] = []
        self._h1_buf: list[str] = []
        self.paragraphs: list[str] = []
        self.h1_title: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.VOID_TAGS:
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_id = f"{attr_map.get('class', '')} {attr_map.get('id', '')}".lower()
        is_skip = (t in self.SKIP_TAGS) or any(bad in cls_id for bad in self.SKIP_CLASS_TOKENS)
        self._stack.append((t, is_skip))
        if is_skip:
            self._skip_count += 1
            return

        if self._skip_count > 0:
            return
        if t in ("p", "li"):
            self._in_p = True
            self._buf = []
        elif t == "h1" and not self.h1_title:
            self._in_h1 = True
            self._h1_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.VOID_TAGS:
            return
        if t in ("p", "li") and self._in_p and self._skip_count == 0:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.paragraphs.append(text)
            self._in_p = False
            self._buf = []
        elif t == "h1" and self._in_h1 and self._skip_count == 0:
            text = re.sub(r"\s+", " ", "".join(self._h1_buf)).strip()
            if text:
                self.h1_title = text
            self._in_h1 = False
            self._h1_buf = []

        # Pop back to matching open tag to stay balanced even on sloppy HTML
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == t:
                popped = self._stack[idx:]
                del self._stack[idx:]
                for _, was_skip in popped:
                    if was_skip:
                        self._skip_count = max(0, self._skip_count - 1)
                break

    def handle_data(self, data: str) -> None:
        if self._skip_count > 0:
            return
        if self._in_p:
            self._buf.append(data)
        elif self._in_h1:
            self._h1_buf.append(data)


def extract_clean_paragraphs_from_html(html_doc: str) -> tuple[str, list[str]]:
    """Parse HTML into (h1_title, [clean paragraphs]) while dropping obvious web chrome."""
    parser = _ParagraphHTMLParser()
    parser.feed(html_doc)
    title = parser.h1_title
    if not title:
        m = re.search(r"<title[^>]*>(.*?)</title>", html_doc, re.I | re.S)
        if m:
            title = html.unescape(re.sub(r"\s+", " ", m.group(1))).strip()
    return title, parser.paragraphs


_BOILERPLATE_PATTERNS = (
    r"outdated browser",
    r"official website of the united states government",
    r"here'?s how you know",
    r"secure \.gov websites",
    r"u\.s\. government is closed",
    r"site will not be updated",
    r"for the latest forecasts",
    r"credit:\s*",
    r"image credit",
    r"nasa/?jpl",
    r"click (?:here|to|on)",
    r"learn more at",
    r"read more:",
    r"watch (?:this|the) video",
    r"subscribe to",
    r"share this page",
    r"last updated:",
    r"all rights reserved",
    r"cookie",
    r"accessibility",
    r"download (?:the |high-res|pdf)",
    r"featured image",
    r"illustration of ",
    r"diagram (?:showing|of) ",
    r"photo (?:by|of|credit)",
    r"editor'?s note",
    r"contact:",
    r"media contact",
    r"news media",
    r"-end-",
)
_BOILERPLATE_RE = re.compile("|".join(_BOILERPLATE_PATTERNS), re.IGNORECASE)


def filter_prose_paragraphs(paragraphs: list[str], *, min_words: int = 12) -> list[str]:
    """Keep substantive verbatim prose paragraphs and discard UI chrome / captions."""
    kept: list[str] = []
    for p in paragraphs:
        p_clean = re.sub(r"\s+", " ", p).strip()
        if not p_clean:
            continue
        if count_words(p_clean) < min_words:
            continue
        if _BOILERPLATE_RE.search(p_clean):
            continue
        # Drop pure URL or credit lines
        if p_clean.startswith(("http://", "https://", "By ", "Credit:", "Image:", "Source:")):
            continue
        kept.append(p_clean)
    return kept


def window_paragraphs_to_target(
    paragraphs: list[str],
    *,
    min_words: int = 150,
    target_words: int = 520,
    max_words: int = 920,
    start_index: int = 0,
) -> tuple[str, int] | None:
    """Take a contiguous verbatim slice of whole paragraphs near target_words.

    Returns (raw_text, next_paragraph_index) or None if not enough text remains.
    """
    if start_index >= len(paragraphs):
        return None
    chosen: list[str] = []
    wc = 0
    idx = start_index
    while idx < len(paragraphs):
        p = paragraphs[idx]
        pw = count_words(p)
        if wc > 0 and (wc + pw) > max_words:
            break
        chosen.append(p)
        wc += pw
        idx += 1
        if wc >= target_words:
            break
    if wc < min_words:
        return None
    return "\n\n".join(chosen), idx


def _build_candidate_from_paragraphs(
    *,
    title: str,
    attribution: str,
    source_url: str,
    license_str: str,
    paragraphs: list[str],
    genre: str,
    target_words: int = 540,
    min_words: int = 150,
    max_words: int = 940,
    preferred_band: int | None = None,
    preferred_skill: str | None = None,
    start_index: int = 0,
) -> dict[str, Any] | None:
    win = window_paragraphs_to_target(
        paragraphs,
        min_words=min_words,
        target_words=target_words,
        max_words=max_words,
        start_index=start_index,
    )
    if win is None:
        return None
    raw_text, _ = win
    raw_text = normalize_display_text(raw_text)
    read = compute_readability(raw_text)
    wc = int(read["words"])
    fk = float(read["fk_grade"])
    bands = suggest_matching_bands(wc, fk)
    if not bands:
        return None

    chosen_band = preferred_band if preferred_band in bands else bands[len(bands) // 2]
    lo_p, hi_p = BAND_WORD_TARGETS[chosen_band].recommended_parts
    num_parts = min(hi_p, max(lo_p, 3 if wc >= 380 else 2))
    try:
        passage = slice_paragraphs_into_parts(raw_text, num_parts=num_parts)
    except ValueError:
        return None

    clean_title = normalize_title(title)
    rec: dict[str, Any] = {
        "title": clean_title,
        "attribution": normalize_display_text(attribution),
        "source_url": source_url.strip(),
        "license": normalize_display_text(license_str),
        "genre": genre,
        "passage": passage,
    }
    if preferred_band in bands:
        rec["preferred_band"] = preferred_band
    if preferred_skill:
        rec["preferred_skill"] = preferred_skill

    cand, errs = screen_candidate(rec)
    if cand is None or errs:
        return None
    return rec


# ---------------------------------------------------------------------------
# Connector 1: NASA Space Place (Public Domain U.S. Gov — Hi-Lo Bands 3-6!)
# ---------------------------------------------------------------------------
NASA_SPACEPLACE_SLUGS: tuple[tuple[str, str], ...] = (
    ("supernova", "What Is a Supernova?"),
    ("black-holes", "What Is a Black Hole?"),
    ("aurora", "What Is an Aurora?"),
    ("tides", "What Causes Tides?"),
    ("hurricanes", "How Do Hurricanes Form?"),
    ("tornadoes", "What Causes Tornadoes?"),
    ("volcanoes2", "What Is a Volcano?"),
    ("earthquakes", "What Causes Earthquakes?"),
    ("eclipses", "What Is an Eclipse?"),
    ("seasons", "What Causes the Seasons?"),
    ("greenhouse", "What Is the Greenhouse Effect?"),
    ("tsunamis", "What Causes a Tsunami?"),
    ("asteroids", "What Is an Asteroid?"),
    ("comets", "What Is a Comet?"),
    ("mars-rovers", "The Mars Rovers"),
    ("solar-flares", "What Is a Solar Flare?"),
    ("atmosphere", "Earth's Atmosphere"),
    ("water-cycle", "The Water Cycle"),
    ("lightning", "What Causes Lightning?"),
    ("ocean-currents", "What Causes Ocean Currents?"),
    ("exoplanets", "What Is an Exoplanet?"),
    ("nebula", "What Is a Nebula?"),
    ("galaxies", "What Is a Galaxy?"),
    ("light-year", "What Is a Light-Year?"),
    ("gps", "How Does GPS Work?"),
    ("dark-matter", "What Is Dark Matter?"),
    ("moon-phases", "Why Does the Moon Have Phases?"),
    ("gravity", "What Is Gravity?"),
    ("all-about-mars", "All About Mars"),
    ("all-about-jupiter", "All About Jupiter"),
    ("all-about-saturn", "All About Saturn"),
    ("all-about-mercury", "All About Mercury"),
    ("all-about-venus", "All About Venus"),
    ("all-about-neptune", "All About Neptune"),
    ("all-about-uranus", "All About Uranus"),
    ("sun-compare", "Our Sun"),
    ("leap-year", "What Is a Leap Year?"),
    ("meteor-shower", "What Is a Meteor Shower?"),
    ("blue-sky", "Why Is the Sky Blue?"),
    ("clouds", "How Do Clouds Form?"),
    ("climate-change", "What Is Climate Change?"),
    ("ocean-warming", "Why Does Ocean Warming Matter?"),
    ("sea-level", "Why Is Sea Level Rising?"),
    ("greenhouse-gas", "Meet the Greenhouse Gases"),
)


def harvest_nasa_spaceplace(limit: int = 35, concurrency: int = 6) -> list[dict[str, Any]]:
    def _one(slug_title: tuple[str, str]) -> dict[str, Any] | None:
        slug, fallback_title = slug_title
        url = f"https://spaceplace.nasa.gov/{slug}/en/"
        try:
            doc = _http_get_text(url, timeout=15)
        except Exception:
            return None
        h1, paras = extract_clean_paragraphs_from_html(doc)
        clean_title = (h1 or fallback_title).replace("| NASA Space Place – NASA Science for Kids", "").strip()
        prose = filter_prose_paragraphs(paras, min_words=10)
        # Drop any overtly kid-facing quiz/activity lines
        prose = [
            p for p in prose
            if not re.search(r"\b(?:print this|play the game|make your own|activity|craft|coloring|fun fact!)\b", p, re.I)
        ]
        # Try Band 3-6 natural window (160-480w)
        return _build_candidate_from_paragraphs(
            title=clean_title,
            attribution=f'NASA Space Place. "{clean_title}." NASA Jet Propulsion Laboratory / NASA Science. U.S. Government work (public domain).',
            source_url=url,
            license_str="Public Domain (U.S. Government Work)",
            paragraphs=prose,
            genre="science",
            min_words=140,
            target_words=340,
            max_words=560,
        )

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for item in ex.map(_one, NASA_SPACEPLACE_SLUGS[:limit]):
            if item:
                results.append(item)
    return results


# ---------------------------------------------------------------------------
# Connector 2: NOAA Ocean Service Facts (Public Domain U.S. Gov — Bands 4-8)
# ---------------------------------------------------------------------------
NOAA_FACT_SLUGS: tuple[str, ...] = (
    "coral",
    "coral_bleach",
    "tides",
    "ripcurrents",
    "tsunami",
    "hurricane-movement",
    "currents",
    "upwelling",
    "estuary",
    "kelp",
    "mangroves",
    "biolum",
    "microplastics",
    "acidification",
    "ninonina",
    "whysalty",
    "gyre",
    "sealevel",
    "kingtides",
    "sargassum",
    "seagrass",
    "wetland",
    "watershed",
    "habharm",
    "deadzone",
    "vents",
    "roguewaves",
    "icebergs",
    "glaciers",
    "sound",
    "sonar",
    "whale-songs",
    "deepest",
    "ocean-oxygen",
    "plastic",
)


def harvest_noaa_facts(limit: int = 35, concurrency: int = 6) -> list[dict[str, Any]]:
    def _one(slug: str) -> dict[str, Any] | None:
        url = f"https://oceanservice.noaa.gov/facts/{slug}.html"
        try:
            doc = _http_get_text(url, timeout=15)
        except Exception:
            return None
        h1, paras = extract_clean_paragraphs_from_html(doc)
        if not h1 or "page not found" in h1.lower() or "404" in h1.lower():
            return None
        prose = filter_prose_paragraphs(paras, min_words=12)
        return _build_candidate_from_paragraphs(
            title=h1,
            attribution=f'National Ocean Service (NOAA). "{h1}." National Oceanic and Atmospheric Administration. U.S. Government work (public domain).',
            source_url=url,
            license_str="Public Domain (U.S. Government Work)",
            paragraphs=prose,
            genre="science",
            min_words=140,
            target_words=380,
            max_words=680,
        )

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for item in ex.map(_one, NOAA_FACT_SLUGS[:limit]):
            if item:
                results.append(item)
    return results


# ---------------------------------------------------------------------------
# Connector 3: NASA Science WordPress REST API (Public Domain U.S. Gov — Bands 7-12)
# ---------------------------------------------------------------------------
def harvest_nasa_science(limit: int = 45) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    per_page = min(50, max(10, limit))
    pages_needed = max(1, (limit + per_page - 1) // per_page)
    for page in range(1, pages_needed + 1):
        url = (
            f"https://science.nasa.gov/wp-json/wp/v2/posts"
            f"?per_page={per_page}&page={page}&_fields=id,link,title,date,content"
        )
        try:
            posts = _http_get_json(url, timeout=20)
        except Exception:
            break
        if not isinstance(posts, list) or not posts:
            break
        for post in posts:
            if len(results) >= limit:
                break
            raw_title = html.unescape(re.sub(r"<[^>]+>", "", (post.get("title") or {}).get("rendered", ""))).strip()
            link = str(post.get("link", "")).strip()
            content_html = (post.get("content") or {}).get("rendered", "")
            date_str = str(post.get("date", ""))[:10]
            if not raw_title or not link or not content_html:
                continue
            _, paras = extract_clean_paragraphs_from_html(content_html)
            prose = filter_prose_paragraphs(paras, min_words=14)
            rec = _build_candidate_from_paragraphs(
                title=raw_title,
                attribution=f'NASA Science. "{raw_title}" ({date_str or "NASA"}). U.S. Government work (public domain).',
                source_url=link,
                license_str="Public Domain (U.S. Government Work)",
                paragraphs=prose,
                genre="science",
                min_words=320,
                target_words=680,
                max_words=1050,
            )
            if rec:
                results.append(rec)
    return results


# ---------------------------------------------------------------------------
# Connector 4: Frontiers for Young Minds via NCBI PMC Open Access (CC BY 4.0)
# ---------------------------------------------------------------------------
def _xml_text(elem: ET.Element) -> str:
    # Drop citation/figure/table cross-refs and strip any empty bracket/paren shells left behind,
    # while keeping prose glossary <xref> terms intact.
    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        tag = child.tag.split("}")[-1].lower()
        if tag in ("fig", "table-wrap", "graphic", "media"):
            if child.tail:
                parts.append(child.tail)
            continue
        if tag == "xref":
            ref_type = (child.attrib.get("ref-type") or "").strip().lower()
            if ref_type in ("bibr", "fig", "table", "supplementary-material"):
                if child.tail:
                    parts.append(child.tail)
                continue
        parts.append(_xml_text(child))
        if child.tail:
            parts.append(child.tail)
    text = re.sub(r"\s+", " ", "".join(parts)).strip()
    while True:
        cleaned = re.sub(r"\s*\[\s*[,;–-]*\s*\]", "", text)
        cleaned = re.sub(r"\s*\(\s*[,;–-]*\s*\)", "", cleaned)
        if cleaned == text:
            break
        text = cleaned
    return re.sub(r"\s+", " ", text).strip()


def harvest_pmc_frontiers_young_minds(limit: int = 20) -> list[dict[str, Any]]:
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pmc&term=%22Front+Young+Minds%22%5Bjournal%5D&retmax={limit}&retmode=json"
    )
    try:
        search_data = _http_get_json(search_url, timeout=20)
    except Exception:
        return []
    ids = (search_data.get("esearchresult") or {}).get("idlist", [])
    if not ids:
        return []

    results: list[dict[str, Any]] = []
    # Fetch in small batches to respect NCBI E-utilities rate guidelines
    for i in range(0, len(ids), 5):
        batch = ids[i : i + 5]
        fetch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=pmc&id={','.join(batch)}&retmode=xml"
        )
        try:
            xml_text = _http_get_text(fetch_url, timeout=25)
            root = ET.fromstring(xml_text)
        except Exception:
            continue

        for art in root.findall(".//article"):
            title_el = art.find(".//title-group/article-title")
            title = _xml_text(title_el) if title_el is not None else ""
            if not title:
                continue

            # Authors
            authors: list[str] = []
            for contrib in art.findall(".//contrib[@contrib-type='author']"):
                sn = contrib.findtext(".//surname") or ""
                gn = contrib.findtext(".//given-names") or ""
                full = f"{gn} {sn}".strip()
                if full:
                    authors.append(full)
            author_str = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
            if not author_str:
                author_str = "Frontiers for Young Minds Authors"

            doi = ""
            pmcid = ""
            for aid in art.findall(".//article-id"):
                id_type = aid.attrib.get("pub-id-type", "")
                if id_type == "doi" and aid.text:
                    doi = aid.text.strip()
                elif id_type == "pmc" and aid.text:
                    pmcid = aid.text.strip()
            year = art.findtext(".//pub-date/year") or ""
            source_url = f"https://doi.org/{doi}" if doi else f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/"

            # Verify open CC-BY license in permissions
            lic_text = " ".join(_xml_text(el) for el in art.findall(".//permissions//license"))
            if "creative commons" not in lic_text.lower() and "cc by" not in lic_text.lower():
                continue

            body = art.find(".//body")
            if body is None:
                continue
            raw_paras = [_xml_text(p) for p in body.findall(".//p")]
            prose = filter_prose_paragraphs(raw_paras, min_words=15)
            clean_title = normalize_title(title)
            rec = _build_candidate_from_paragraphs(
                title=clean_title,
                attribution=f'{author_str}. "{clean_title}." Frontiers for Young Minds ({year or "CC BY"}).',
                source_url=source_url,
                license_str="CC BY 4.0 (Frontiers for Young Minds)",
                paragraphs=prose,
                genre="science",
                min_words=240,
                target_words=520,
                max_words=860,
            )
            if rec:
                results.append(rec)
        time.sleep(0.4)
    return results


# ---------------------------------------------------------------------------
# Connector 5: Wikisource MediaWiki API (Public Domain U.S.)
# Includes Classic Translations + Literature + Memoir + Journalism + Speeches
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WikisourceSpec:
    page_title: str
    display_title: str
    attribution: str
    genre: str  # literary | memoir | primary_source | history | classic_translation
    target_words: int = 580
    min_words: int = 200
    max_words: int = 920
    preferred_skill: str | None = None
    skip_initial_paras: int = 0


WIKISOURCE_CATALOG: tuple[WikisourceSpec, ...] = (
    # --- Classic Translations (Public Domain U.S.) ---
    WikisourceSpec(
        page_title="The_Odyssey_(Butler)/Book_IX",
        display_title='From "The Odyssey," Book IX (The Cyclops)',
        attribution="Homer. The Odyssey, Book IX. Translated by Samuel Butler (1900). Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=580,
        preferred_skill="inference",
        skip_initial_paras=2,
    ),
    WikisourceSpec(
        page_title="The_Odyssey_(Butler)/Book_XII",
        display_title='From "The Odyssey," Book XII (The Sirens and Scylla)',
        attribution="Homer. The Odyssey, Book XII. Translated by Samuel Butler (1900). Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=560,
        preferred_skill="craft_and_perspective",
        skip_initial_paras=2,
    ),
    WikisourceSpec(
        page_title="The_Art_of_War_(Giles)",
        display_title='From "The Art of War": Laying Plans',
        attribution="Sun Tzu. The Art of War, Chapter I: Laying Plans. Translated by Lionel Giles (1910). Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=340,
        min_words=180,
        max_words=520,
        preferred_skill="argument_evidence",
        skip_initial_paras=1,
    ),
    WikisourceSpec(
        page_title="Atlanta_Compromise",
        display_title="From the Atlanta Exposition Address (1895)",
        attribution="Washington, Booker T. Atlanta Exposition Address (September 18, 1895). Wikisource, public domain in the United States.",
        genre="primary_source",
        target_words=380,
        min_words=220,
        max_words=540,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Life_and_Works_of_Abraham_Lincoln/Volume_4/A_House_Divided_Against_Itself_Cannot_Stand",
        display_title='From the "House Divided" Speech (1858)',
        attribution='Lincoln, Abraham. "A House Divided Against Itself Cannot Stand" (June 16, 1858). Wikisource, public domain in the United States.',
        genre="primary_source",
        target_words=360,
        min_words=220,
        max_words=520,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Life_and_Works_of_Abraham_Lincoln/Volume_9/Greeley,_Horace",
        display_title="Abraham Lincoln's Letter to Horace Greeley (1862)",
        attribution="Lincoln, Abraham. Letter to Horace Greeley (August 22, 1862). Wikisource, public domain in the United States.",
        genre="primary_source",
        target_words=320,
        min_words=180,
        max_words=460,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="The_Souls_of_Black_Folk_(2nd_ed)/Chapter_3",
        display_title='From "The Souls of Black Folk": Of Mr. Booker T. Washington and Others',
        attribution="Du Bois, W. E. B. The Souls of Black Folk (1903), Chapter III. Wikisource, public domain in the United States.",
        genre="primary_source",
        target_words=460,
        min_words=240,
        max_words=600,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Twenty-three_Tales/Three_Questions",
        display_title='From "Three Questions"',
        attribution='Tolstoy, Leo. "Three Questions," in Twenty-three Tales (1906). Translated by Louise and Aylmer Maude. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=440,
        min_words=180,
        max_words=680,
        preferred_skill="main_idea",
    ),
    WikisourceSpec(
        page_title="Twenty-three_Tales/How_Much_Land_Does_a_Man_Need?",
        display_title='From "How Much Land Does a Man Need?"',
        attribution='Tolstoy, Leo. "How Much Land Does a Man Need?" in Twenty-three Tales (1906). Translated by Louise and Aylmer Maude. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=340,
        min_words=180,
        max_words=420,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="Twenty-three_Tales/The_Imp_and_the_Crust",
        display_title='From "The Imp and the Crust"',
        attribution='Tolstoy, Leo. "The Imp and the Crust," in Twenty-three Tales (1906). Translated by Louise and Aylmer Maude. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=320,
        min_words=180,
        max_words=420,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="Twenty-three_Tales/Where_Love_Is,_God_Is",
        display_title='From "Where Love Is, God Is"',
        attribution='Tolstoy, Leo. "Where Love Is, God Is," in Twenty-three Tales (1906). Translated by Louise and Aylmer Maude. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=340,
        min_words=180,
        max_words=420,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="The_Bet_and_Other_Stories/The_Bet",
        display_title='From "The Bet"',
        attribution='Chekhov, Anton. "The Bet," in The Bet and Other Stories (1915). Translated by S. S. Koteliansky and J. M. Murry. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=620,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="The_Complete_Short_Stories_of_Guy_de_Maupassant/The_Diamond_Necklace",
        display_title='From "The Diamond Necklace"',
        attribution='Maupassant, Guy de. "The Diamond Necklace" (1884). Public-domain English translation on Wikisource.',
        genre="classic_translation",
        target_words=360,
        min_words=180,
        max_words=520,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="The_Odd_Number/The_Piece_of_String",
        display_title='From "The Piece of String"',
        attribution='Maupassant, Guy de. "The Piece of String," in The Odd Number (1889). Translated by Jonathan Sturges. Wikisource, public domain in the United States.',
        genre="classic_translation",
        target_words=440,
        min_words=220,
        max_words=600,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="Apology_(Plato)",
        display_title='From Plato\'s "Apology" (Socrates Before the Court)',
        attribution="Plato. Apology. Translated by Benjamin Jowett (1871). Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=740,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Works_of_Jules_Verne/Twenty_Thousand_Leagues_Under_the_Sea/Chapter_1",
        display_title='From "Twenty Thousand Leagues Under the Seas": A Shifting Reef',
        attribution="Verne, Jules. Twenty Thousand Leagues Under the Seas (1870), Chapter 1. Public-domain English translation on Wikisource.",
        genre="classic_translation",
        target_words=560,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="Around_the_World_in_Eighty_Days_(Towle)/Chapter_1",
        display_title='From "Around the World in Eighty Days": Phileas Fogg',
        attribution="Verne, Jules. Around the World in Eighty Days (1873), Chapter 1. Translated by George Makepeace Towle. Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=420,
        min_words=220,
        max_words=580,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="History_of_the_Peloponnesian_War/Book_2",
        display_title='From "History of the Peloponnesian War": Book II',
        attribution="Thucydides. History of the Peloponnesian War, Book II. Translated by Richard Crawley (1874). Wikisource, public domain in the United States.",
        genre="classic_translation",
        target_words=780,
        preferred_skill="argument_evidence",
    ),
    # --- Investigative Journalism, Memoir, Speeches & Primary Sources (Public Domain U.S.) ---
    WikisourceSpec(
        page_title="Ain't_I_a_Woman?",
        display_title="Ain't I a Woman? (1851 Speech)",
        attribution='Truth, Sojourner. "Ain\'t I a Woman?" (Women\'s Convention, Akron, Ohio, 1851). Wikisource, public domain in the United States.',
        genre="primary_source",
        target_words=320,
        min_words=180,
        max_words=480,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Gettysburg_Address",
        display_title="The Gettysburg Address",
        attribution="Lincoln, Abraham. The Gettysburg Address (November 19, 1863). Wikisource, public domain in the United States.",
        genre="primary_source",
        target_words=275,
        min_words=180,
        max_words=380,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Ten_Days_in_a_Mad-House/Chapter_1",
        display_title='From "Ten Days in a Mad-House": A Delicate Mission',
        attribution="Bly, Nellie (Elizabeth Cochrane Seaman). Ten Days in a Mad-House (1887), Chapter 1. Wikisource, public domain in the United States.",
        genre="memoir",
        target_words=560,
        preferred_skill="main_idea",
    ),
    WikisourceSpec(
        page_title="Up_From_Slavery/Chapter_1",
        display_title='From "Up From Slavery": A Slave Among Slaves',
        attribution="Washington, Booker T. Up From Slavery (1901), Chapter 1. Wikisource, public domain in the United States.",
        genre="memoir",
        target_words=380,
        min_words=220,
        max_words=540,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="Up_From_Slavery/Chapter_3",
        display_title='From "Up From Slavery": The Struggle for an Education',
        attribution="Washington, Booker T. Up From Slavery (1901), Chapter 3. Wikisource, public domain in the United States.",
        genre="memoir",
        target_words=480,
        min_words=240,
        max_words=640,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="What_to_the_Slave_is_the_Fourth_of_July?",
        display_title='From "What to the Slave Is the Fourth of July?"',
        attribution='Douglass, Frederick. "What to the Slave Is the Fourth of July?" (July 5, 1852). Wikisource, public domain in the United States.',
        genre="primary_source",
        target_words=780,
        preferred_skill="argument_evidence",
    ),
    WikisourceSpec(
        page_title="Abraham_Lincoln's_Second_Inaugural_Address",
        display_title="Abraham Lincoln's Second Inaugural Address",
        attribution="Lincoln, Abraham. Second Inaugural Address (March 4, 1865). Wikisource, public domain in the United States.",
        genre="primary_source",
        target_words=720,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="On_Women's_Rights_to_Vote",
        display_title="On Women's Rights to Vote",
        attribution='Anthony, Susan B. "On Women\'s Rights to Vote" (1873). Wikisource, public domain in the United States.',
        genre="primary_source",
        target_words=560,
        min_words=260,
        max_words=760,
        preferred_skill="argument_evidence",
    ),
    # --- Public Domain Short Fiction & Narrative Prose (Bands 4-12) ---
    WikisourceSpec(
        page_title="The_Call_of_the_Wild_(London)/Chapter_1",
        display_title='From "The Call of the Wild": Into the Primitive',
        attribution="London, Jack. The Call of the Wild (1903), Chapter 1. Wikisource, public domain in the United States.",
        genre="literary",
        target_words=350,
        min_words=180,
        max_words=420,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="The_ransom_of_Red_Chief_and_other_O._Henry_stories_for_boys/The_Ransom_Of_Red_Chief",
        display_title='From "The Ransom of Red Chief"',
        attribution='O. Henry (William Sydney Porter). "The Ransom of Red Chief" (1910). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=360,
        min_words=180,
        max_words=420,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="The_Four_Million/After_Twenty_Years",
        display_title='From "After Twenty Years"',
        attribution='O. Henry (William Sydney Porter). "After Twenty Years," in The Four Million (1906). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=350,
        min_words=180,
        max_words=440,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="The_Adventures_of_Tom_Sawyer/Chapter_2",
        display_title='From "The Adventures of Tom Sawyer": The Whitewashed Fence',
        attribution="Twain, Mark. The Adventures of Tom Sawyer (1876), Chapter 2. Wikisource, public domain in the United States.",
        genre="literary",
        target_words=360,
        min_words=180,
        max_words=420,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="Life_on_the_Mississippi/Chapter_4",
        display_title='From "Life on the Mississippi": The Boys\' Ambition',
        attribution="Twain, Mark. Life on the Mississippi (1883), Chapter 4. Wikisource, public domain in the United States.",
        genre="memoir",
        target_words=420,
        min_words=240,
        max_words=580,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="Poe's_Tales_of_Mystery_and_Imagination/The_Tell-Tale_Heart",
        display_title='From "The Tell-Tale Heart"',
        attribution='Poe, Edgar Allan. "The Tell-Tale Heart" (1843). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=420,
        min_words=240,
        max_words=580,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="The_Adventures_of_Sherlock_Holmes_(1892,_US)/The_Adventure_of_the_Speckled_Band",
        display_title='From "The Adventure of the Speckled Band"',
        attribution='Doyle, Arthur Conan. "The Adventure of the Speckled Band," in The Adventures of Sherlock Holmes (1892). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=580,
        min_words=360,
        max_words=780,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="The_Strand_Magazine/Volume_2/Issue_8/The_Red-Headed_League",
        display_title='From "The Red-Headed League"',
        attribution='Doyle, Arthur Conan. "The Red-Headed League," The Strand Magazine (1891). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=640,
        min_words=420,
        max_words=880,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="The_Collected_Works_of_Ambrose_Bierce/Volume_2/An_Occurrence_at_Owl_Creek_Bridge",
        display_title='From "An Occurrence at Owl Creek Bridge"',
        attribution='Bierce, Ambrose. "An Occurrence at Owl Creek Bridge" (1890). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=620,
        min_words=420,
        max_words=860,
        preferred_skill="inference",
    ),
    WikisourceSpec(
        page_title="The_War_of_the_Worlds/Book_1/Chapter_1",
        display_title='From "The War of the Worlds": The Eve of the War',
        attribution="Wells, H. G. The War of the Worlds (1898), Book 1, Chapter 1. Wikisource, public domain in the United States.",
        genre="literary",
        target_words=680,
        preferred_skill="craft_and_perspective",
    ),
    WikisourceSpec(
        page_title="The_Open_Boat",
        display_title='From "The Open Boat"',
        attribution='Crane, Stephen. "The Open Boat" (1897). Wikisource, public domain in the United States.',
        genre="literary",
        target_words=540,
        preferred_skill="craft_and_perspective",
    ),
)


def _fetch_wikisource_paragraphs(page_title: str) -> tuple[list[str], str] | None:
    """Fetch clean verbatim paragraphs from Wikisource using action=parse (polite single request)."""
    url = (
        "https://en.wikisource.org/w/api.php?action=parse"
        f"&page={urllib.parse.quote(page_title)}&redirects=1"
        "&prop=text&format=json"
    )
    try:
        data = _http_get_json(url, timeout=18)
    except Exception:
        return None
    parse_obj = data.get("parse")
    if not isinstance(parse_obj, dict):
        return None
    html_body = (parse_obj.get("text") or {}).get("*", "")
    if not html_body:
        return None
    resolved_title = str(parse_obj.get("title", page_title)).replace(" ", "_")
    fullurl = f"https://en.wikisource.org/wiki/{urllib.parse.quote(resolved_title, safe='/_:(),-')}"
    _, raw_paras = extract_clean_paragraphs_from_html(html_body)
    prose = filter_prose_paragraphs(raw_paras, min_words=12)
    # Also drop short Wikisource metadata lines at top/bottom
    cleaned: list[str] = []
    for p in prose:
        if re.match(r"^(?:chapter|book|section|part|contents|notes|footnotes|translated by|published in|sister projects)\b", p, re.I) and count_words(p) < 28:
            continue
        cleaned.append(p)
    return (cleaned, fullurl) if cleaned else None


def harvest_wikisource(limit: int = 40, concurrency: int = 1) -> list[dict[str, Any]]:
    """Politely fetch Wikisource classics & PD translations sequentially to avoid 429 rate limits."""
    del concurrency  # Wikimedia API prefers sequential polite requests
    results: list[dict[str, Any]] = []
    for spec in WIKISOURCE_CATALOG[:limit]:
        fetched = _fetch_wikisource_paragraphs(spec.page_title)
        time.sleep(0.55)
        if not fetched:
            continue
        prose, fullurl = fetched
        if spec.skip_initial_paras and len(prose) > spec.skip_initial_paras + 2:
            prose = prose[spec.skip_initial_paras :]
        rec = _build_candidate_from_paragraphs(
            title=spec.display_title,
            attribution=spec.attribution,
            source_url=fullurl,
            license_str="Public Domain (U.S.)",
            paragraphs=prose,
            genre=spec.genre,
            min_words=spec.min_words,
            target_words=spec.target_words,
            max_words=spec.max_words,
            preferred_skill=spec.preferred_skill,
        )
        if rec:
            results.append(rec)
    return results


def harvest_pilot_sources() -> list[dict[str, Any]]:
    pilot_path = REPO_ROOT / "tools" / "human_pilot_sources.json"
    if not pilot_path.is_file():
        return []
    data = json.loads(pilot_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for src in data.get("sources", []):
        cand, errs = screen_candidate(src)
        if cand and not errs:
            out.append({
                "title": src["title"],
                "attribution": src["attribution"],
                "source_url": src["source_url"],
                "license": src["license"],
                "genre": "science" if "NASA" in src["attribution"] else ("memoir" if "Douglass" in src["attribution"] else "literary"),
                "preferred_band": src.get("target_grade"),
                "preferred_skill": src.get("skill"),
                "passage": src["passage"],
            })
    return out


ALL_CONNECTORS = ("pilot", "nasa_spaceplace", "noaa_facts", "nasa_science", "pmc_fym", "wikisource")


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest verbatim legally vetted human texts across Bands 3-12")
    ap.add_argument("--sources", default="all", help=f"Comma-separated list from {','.join(ALL_CONNECTORS)} or 'all'")
    ap.add_argument("--out", default="staging/harvested_candidates.json", help="Output candidate JSON path")
    ap.add_argument("--nasa-limit", type=int, default=45, help="Max NASA Science WP posts to harvest")
    ap.add_argument("--fym-limit", type=int, default=25, help="Max Frontiers for Young Minds articles via PMC OA")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    selected = list(ALL_CONNECTORS) if args.sources.strip().lower() == "all" else [
        s.strip() for s in args.sources.split(",") if s.strip()
    ]
    for s in selected:
        if s not in ALL_CONNECTORS:
            ap.error(f"Unknown source connector {s!r}; choose from {ALL_CONNECTORS}")

    all_candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    connector_counts: dict[str, int] = {}

    def _add(name: str, items: list[dict[str, Any]]) -> None:
        added = 0
        for it in items:
            u = it["source_url"].strip().lower()
            if u in seen_urls or u in EXCLUDED_SOURCE_URLS:
                continue
            seen_urls.add(u)
            all_candidates.append(it)
            added += 1
        connector_counts[name] = added
        print(f"  [{name:<15}] harvested {added} valid verbatim candidate(s)")

    print(f"Harvesting verbatim human sources ({', '.join(selected)})...")
    t0 = time.perf_counter()
    if "pilot" in selected:
        _add("pilot", harvest_pilot_sources())
    if "nasa_spaceplace" in selected:
        _add("nasa_spaceplace", harvest_nasa_spaceplace(concurrency=args.concurrency))
    if "noaa_facts" in selected:
        _add("noaa_facts", harvest_noaa_facts(concurrency=args.concurrency))
    if "nasa_science" in selected:
        _add("nasa_science", harvest_nasa_science(limit=args.nasa_limit))
    if "pmc_fym" in selected:
        _add("pmc_fym", harvest_pmc_frontiers_young_minds(limit=args.fym_limit))
    if "wikisource" in selected:
        _add("wikisource", harvest_wikisource(concurrency=args.concurrency))

    elapsed = time.perf_counter() - t0
    band_hits = {b: 0 for b in range(3, 13)}
    for rec in all_candidates:
        cand, _ = screen_candidate(rec)
        if cand:
            for b in cand.matching_bands:
                band_hits[b] += 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest_name": "harvested_candidates",
        "description": "Verbatim human-written candidate passages with full legal attribution and license notices.",
        "connector_counts": connector_counts,
        "candidates": all_candidates,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nHarvest complete in {elapsed:.1f}s -> {out_path} ({len(all_candidates)} unique valid candidates)")
    print("Deterministic band fit counts (a candidate may fit >1 band):")
    print("  " + "  ".join(f"B{b}:{band_hits[b]}" for b in range(3, 13)))


if __name__ == "__main__":
    main()
