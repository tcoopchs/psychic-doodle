#!/usr/bin/env python3
"""xAI-ready Human Source Screener, LLM Ranker, and Wave Manifest Builder.

CORE EDITORIAL & LEGAL RULES (STRICT):
  1. 100% Verbatim Human-Written Passages Only:
     Never rewrites, simplifies, or alters a single word of any source text.
     Candidates outside a band's flexible word-count or readability envelope
     are rejected cleanly or routed to a band they naturally fit.
  2. Verified Legal Attribution & License Notices Required:
     Supports U.S. federal public-domain works (NASA, NPS, NOAA, USGS, LOC),
     pre-1930 public-domain literature/journalism (Project Gutenberg, Wikisource,
     Standard Ebooks), freely licensed/public-domain classic translations
     (MIT Classics, Perseus, Gutenberg/Wikisource), and open-licensed modern
     works (CC-BY, CC-BY-ND, CC-BY-SA) with complete attribution, source_url,
     and license fields preserved verbatim into every lesson.

Workflow:
  # 1. Verify live xAI connectivity (uses XAI_API_KEY from .env automatically)
  python3 tools/source_ranker.py --check

  # 2. Screen candidate sources locally at $0 + see Band x Skill coverage & cost estimate
  python3 tools/source_ranker.py --candidates tools/human_pilot_sources.json --screen-only

  # 3. Rank screened candidates with xAI (grok-4.3), resumable via JSONL cache
  python3 tools/source_ranker.py \\
      --candidates staging/candidates.json \\
      --cache staging/ranked_sources.jsonl \\
      --backend xai --concurrency 4

  # 4. Export a Wave 1 (60-slot) or Wave 2 (120-slot) manifest for tools/lesson_factory.py
  python3 tools/source_ranker.py \\
      --candidates staging/candidates.json \\
      --cache staging/ranked_sources.jsonl \\
      --export-manifest staging/wave1_sources.json \\
      --wave 1
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.grader import load_dotenv
from coach.schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    compute_readability,
    count_words,
    suggest_matching_bands,
    validate_source_passage,
)
from tools.lesson_factory import LLMClient

load_dotenv()

VALID_GENRES = (
    "nonfiction",
    "science",
    "history",
    "primary_source",
    "literary",
    "memoir",
    "classic_translation",
)
LITERARY_GENRES = {"literary", "memoir", "classic_translation"}
SKILL_ORDER = (
    "vocab",
    "main_idea",
    "inference",
    "text_structure",
    "argument_evidence",
    "craft_and_perspective",
)

_TITLE_MINOR_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
    "nor", "of", "on", "onto", "or", "over", "per", "the", "to", "up", "via", "with",
}
_TITLE_ACRONYMS = {
    "NASA", "NOAA", "USGS", "NPS", "GPS", "DNA", "RNA", "AI", "U.S.",
    "NGC", "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "CVI",
}
_DISPLAY_HYGIENE_TRANS = str.maketrans({
    "\u00a0": " ",  # NBSP
    "\u2009": " ",  # thin space
    "\u200a": " ",  # hair space
    "\u202f": " ",  # narrow NBSP
    "\u2011": "-",  # non-breaking hyphen
    "\u00ad": "",   # soft hyphen
    "\u200b": "",   # zero-width space
    "\ufeff": "",   # BOM
})


def normalize_display_text(text: str) -> str:
    """Apply lossless typography/whitespace hygiene to verbatim human text.

    Preserves every word, spelling, punctuation mark, and paragraph break while
    removing invisible soft hyphens, exotic Unicode spaces, and stray double spaces.
    """
    cleaned = text.translate(_DISPLAY_HYGIENE_TRANS)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    return "\n\n".join(paras)


def normalize_title(title: str) -> str:
    """Normalize ALL-CAPS titles and stray whitespace into clean Title Case."""
    s = re.sub(r"\s+", " ", title.translate(_DISPLAY_HYGIENE_TRANS)).strip()
    if not s:
        return s
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return s
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    if upper_ratio < 0.72:
        return s

    # Convert ALL-CAPS title to clean Title Case while preserving acronyms & punctuation
    words = s.split(" ")
    out: list[str] = []
    after_break = True
    for idx, raw_w in enumerate(words):
        m = re.match(r'^([^A-Za-z0-9]*)([A-Za-z0-9.\'’\-]+)([^A-Za-z0-9]*)$', raw_w)
        if not m:
            out.append(raw_w)
            after_break = raw_w.endswith((":", "—", "-", "?", "!"))
            continue
        lead, core, trail = m.groups()
        core_up = core.upper()
        if core_up in _TITLE_ACRONYMS:
            fixed = core_up
        elif "-" in core:
            segs = core.split("-")
            fixed = "-".join(
                seg.upper() if seg.upper() in _TITLE_ACRONYMS else seg.capitalize()
                for seg in segs
            )
        else:
            low = core.lower()
            is_last = idx == len(words) - 1
            if (not after_break) and (not is_last) and low in _TITLE_MINOR_WORDS:
                fixed = low
            else:
                fixed = low.capitalize()
        out.append(f"{lead}{fixed}{trail}")
        after_break = trail.endswith((":", "—", "?", "!")) or core.endswith(":")
    return " ".join(out)

RANKER_SYSTEM_PROMPT = """You are a senior middle/high-school reading curriculum editor selecting authentic, verbatim human-written passages for a guided reading coach (Grades 6-12, spanning reading Bands 3 through 12).

CRITICAL RULES:
1. You NEVER rewrite or edit the passage text. You ONLY evaluate whether this verbatim excerpt belongs in the curriculum, which allowed reading band fits best, and which canonical skills it teaches best.
2. Audience is ALWAYS middle-school and high-school students (Grades 6-12) — even for lower reading bands (Bands 3-6, "hi-lo" texts). Reject passages that sound babyish, cutesy, or written for young children.
3. Self-containedness & Spoiler Guardrail:
   - The excerpt must stand on its own without confusing references to unshown prior chapters.
   - Flag `has_spoiler_cliffhanger: true` if it is a hyper-famous story cut right before an iconic twist/ending that an LLM or reader would know from outside memory (e.g., cutting "The Gift of the Magi" right as Della lets down her hair). Prefer self-contained scenes or lesser-known works.
4. Choose `recommended_band` STRICTLY from the `matching_bands` list provided in the payload.
5. Choose `recommended_skills` (1 to 2 ordered skills) strictly from:
   - "vocab": rich context clues for multiple meaningful words/idioms
   - "main_idea": clear overarching claim/thesis developed across multiple parts
   - "inference": strong unspoken motivation, subtext, or unstated cause/effect grounded in concrete details
   - "text_structure": clear process, sequence, comparison, or cause-and-effect architecture
   - "argument_evidence": explicit claim backed by data, examples, trade-offs, or a flaw/caveat readers can evaluate
   - "craft_and_perspective": distinctive narrator POV, tone, imagery, irony, or rhetorical framing (ideal for essays, speeches, literature, and classic translations)

Return ONLY valid JSON with these exact keys:
{
  "keep": true or false,
  "rejection_reason": "" (empty string if keep is true; concise reason if false),
  "scores": {
    "engagement": 1-5,
    "self_contained": 1-5,
    "register_fit": 1-5,
    "skill_fit": 1-5
  },
  "has_spoiler_cliffhanger": true or false,
  "recommended_band": integer from matching_bands,
  "recommended_skills": ["primary_skill", "optional_secondary_skill"],
  "genre": one of "nonfiction" | "science" | "history" | "primary_source" | "literary" | "memoir" | "classic_translation",
  "topic_tag": "2-4 word topic label",
  "skill_focus": "One concrete sentence telling the Pass B author what textual moves and details the 5 questions should target.",
  "notes": "One concise editorial sentence justifying the rating."
}"""


@dataclass(frozen=True)
class ScreenedCandidate:
    candidate_id: str
    title: str
    attribution: str
    source_url: str
    license: str
    passage: dict[str, str]
    word_count: int
    fk_grade: float
    matching_bands: tuple[int, ...]
    preferred_skill: str | None = None
    preferred_band: int | None = None
    author_key: str = ""
    genre_hint: str = ""


def _ordered_part_keys(passage: dict[str, Any]) -> list[str]:
    def _sort_key(k: str) -> tuple[int, str]:
        m = re.match(r"^part_(\d+)$", k)
        return (int(m.group(1)), k) if m else (9999, k)

    return sorted(passage.keys(), key=_sort_key)


def candidate_fingerprint(source_url: str, passage: dict[str, str]) -> str:
    """Stable content hash so cache lookup is deterministic across runs."""
    ordered = "\n\n".join(passage[k] for k in _ordered_part_keys(passage))
    raw = f"{source_url.strip()}\n{ordered}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def extract_author_key(attribution: str) -> str:
    """Best-effort normalized author/org key to encourage band diversity."""
    attr = (attribution or "").strip()
    if not attr:
        return "unknown"
    head = attr.split(".", 1)[0].strip()
    head = re.sub(r"\([^)]*\)", "", head).strip()
    head = re.sub(r"[^a-z0-9\s]+", "", head.lower()).strip()
    return head[:40] or "unknown"


def slice_paragraphs_into_parts(
    raw_text: str,
    *,
    num_parts: int = 3,
    min_part_words: int = 35,
) -> dict[str, str]:
    """Deterministically group verbatim paragraphs into balanced part_1..part_N chunks.

    NEVER edits, rewords, or trims characters inside any paragraph; only groups
    contiguous paragraphs separated by blank lines.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw_text.strip()) if p.strip()]
    if not paragraphs:
        raise ValueError("Cannot slice empty raw_text.")
    if num_parts < 1:
        raise ValueError("num_parts must be >= 1.")
    if len(paragraphs) < num_parts:
        num_parts = len(paragraphs)

    para_words = [count_words(p) for p in paragraphs]
    total_words = sum(para_words)
    if total_words < min_part_words:
        raise ValueError(f"Passage too short ({total_words}w) to slice into substantive parts.")

    # Reduce num_parts until every resulting part can reasonably meet min_part_words
    while num_parts > 1 and (total_words // num_parts) < min_part_words:
        num_parts -= 1

    # Dynamic programming partition minimizing max deviation from target part size
    # while keeping every part >= min_part_words when possible.
    target = total_words / num_parts
    n = len(paragraphs)
    prefix = [0]
    for w in para_words:
        prefix.append(prefix[-1] + w)

    inf = 10**18
    dp = [[inf] * (n + 1) for _ in range(num_parts + 1)]
    parent = [[-1] * (n + 1) for _ in range(num_parts + 1)]
    dp[0][0] = 0.0

    for k in range(1, num_parts + 1):
        for end in range(k, n - (num_parts - k) + 1):
            for start in range(k - 1, end):
                if dp[k - 1][start] >= inf:
                    continue
                seg_w = prefix[end] - prefix[start]
                penalty = (seg_w - target) ** 2
                if seg_w < min_part_words:
                    penalty += 10**9 + (min_part_words - seg_w) * 10**6
                cand_cost = dp[k - 1][start] + penalty
                if cand_cost < dp[k][end]:
                    dp[k][end] = cand_cost
                    parent[k][end] = start

    # Reconstruct boundaries
    bounds: list[tuple[int, int]] = []
    cur = n
    for k in range(num_parts, 0, -1):
        prev = parent[k][cur]
        if prev < 0:
            raise ValueError("Failed to partition paragraphs cleanly.")
        bounds.append((prev, cur))
        cur = prev
    bounds.reverse()

    return {
        f"part_{idx}": "\n\n".join(paragraphs[a:b])
        for idx, (a, b) in enumerate(bounds, start=1)
    }


def _choose_part_count_for_text(raw_text: str, preferred_band: int | None = None) -> int:
    wc = count_words(raw_text)
    if preferred_band in BAND_WORD_TARGETS:
        lo, hi = BAND_WORD_TARGETS[preferred_band].recommended_parts
        return min(hi, max(lo, 3 if wc >= 420 else 2))
    if wc < 280:
        return 2
    if wc < 720:
        return 3
    return 4


def _legal_notice_errors(raw: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not str(raw.get("title", "")).strip():
        errs.append("Missing title")
    attr = str(raw.get("attribution", "")).strip()
    if not attr:
        errs.append("Missing legal attribution")
    url = str(raw.get("source_url", "")).strip()
    if not url or not re.match(r"^https?://", url, re.IGNORECASE):
        errs.append("Missing or invalid source_url (must start with http:// or https://)")
    lic = str(raw.get("license", "")).strip()
    if not lic:
        errs.append("Missing explicit license notice (e.g., 'Public Domain (U.S.)', 'CC BY 4.0', 'CC BY-ND 4.0')")
    return errs


def screen_candidate(raw: dict[str, Any]) -> tuple[ScreenedCandidate | None, list[str]]:
    """Deterministically screen one candidate at $0 without altering its prose."""
    errs = _legal_notice_errors(raw)
    if errs:
        return None, errs

    preferred_band = raw.get("target_grade") or raw.get("preferred_band")
    preferred_band_int = int(preferred_band) if preferred_band is not None else None
    preferred_skill = str(raw.get("skill") or raw.get("preferred_skill") or "").strip() or None
    if preferred_skill and preferred_skill not in CANONICAL_SKILLS:
        preferred_skill = None

    passage = raw.get("passage")
    if isinstance(passage, dict) and passage:
        passage_dict = {k: normalize_display_text(str(v)) for k, v in passage.items()}
    elif isinstance(raw.get("raw_text"), str) and raw["raw_text"].strip():
        raw_text = normalize_display_text(raw["raw_text"])
        desired_parts = int(raw.get("num_parts") or _choose_part_count_for_text(raw_text, preferred_band_int))
        try:
            passage_dict = slice_paragraphs_into_parts(raw_text, num_parts=desired_parts)
        except ValueError as exc:
            return None, [str(exc)]
    else:
        return None, ["Candidate must provide non-empty 'passage' dict or 'raw_text' string."]

    full_text = "\n\n".join(passage_dict[k] for k in _ordered_part_keys(passage_dict))
    readability = compute_readability(full_text)
    wc = int(readability["words"])
    fk = float(readability["fk_grade"])

    candidate_bands = suggest_matching_bands(wc, fk)
    valid_bands: list[int] = []
    rejection_notes: list[str] = []
    for band in candidate_bands:
        b_errs, _, _ = validate_source_passage(
            passage_dict,
            band,
            attribution=str(raw["attribution"]),
            check_human_source=True,
        )
        if not b_errs:
            valid_bands.append(band)
        else:
            rejection_notes.append(f"Band {band}: {b_errs[0]}")

    if not valid_bands:
        if not candidate_bands:
            return None, [
                f"No band 3-12 matches word_count={wc}w & FK={fk:.1f} — reject source rather than altering human prose."
            ]
        return None, rejection_notes[:3]

    cid = str(raw.get("candidate_id") or candidate_fingerprint(str(raw["source_url"]), passage_dict))
    return (
        ScreenedCandidate(
            candidate_id=cid,
            title=normalize_title(str(raw["title"]).strip()),
            attribution=normalize_display_text(str(raw["attribution"]).strip()),
            source_url=str(raw["source_url"]).strip(),
            license=normalize_display_text(str(raw["license"]).strip()),
            passage=passage_dict,
            word_count=wc,
            fk_grade=fk,
            matching_bands=tuple(valid_bands),
            preferred_skill=preferred_skill,
            preferred_band=preferred_band_int if preferred_band_int in valid_bands else None,
            author_key=extract_author_key(str(raw["attribution"])),
            genre_hint=str(raw.get("genre", "")).strip().lower(),
        ),
        [],
    )


def load_candidate_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Load candidate dicts from JSON manifests ({sources:[...]} or [...]) or JSONL files."""
    records: list[dict[str, Any]] = []
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if path.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        else:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get("sources"), list):
                records.extend(parsed["sources"])
            elif isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
                records.extend(parsed["candidates"])
            elif isinstance(parsed, list):
                records.extend(parsed)
            else:
                raise ValueError(f"Unsupported candidate file format in {path}")
    return records


def _mock_rank_candidate(cand: ScreenedCandidate) -> dict[str, Any]:
    """Deterministic offline ranker for $0 tests and dry-runs."""
    full_text = "\n\n".join(cand.passage[k] for k in _ordered_part_keys(cand.passage)).lower()
    attr_low = cand.attribution.lower()

    if cand.preferred_skill:
        primary_skill = cand.preferred_skill
    elif any(w in full_text for w in ("percent", "%", "study", "data", "researchers", "evidence", "claim")):
        primary_skill = "argument_evidence"
    elif any(w in full_text for w in ("first,", "next,", "then,", "process", "because", "causes")):
        primary_skill = "text_structure"
    elif any(w in full_text for w in ("she ", "he ", "whirled", "whispered", "eyes")):
        primary_skill = "inference"
    else:
        primary_skill = "main_idea"

    secondary = "vocab" if primary_skill != "vocab" else "main_idea"
    rec_band = cand.preferred_band or cand.matching_bands[len(cand.matching_bands) // 2]

    if cand.genre_hint in VALID_GENRES:
        genre = cand.genre_hint
    elif "translat" in attr_low:
        genre = "classic_translation"
    elif any(w in attr_low for w in ("nasa", "noaa", "usgs", "frontiers", "science")):
        genre = "science"
    elif any(w in attr_low for w in ("nps", "national park", "library of congress", "archives")):
        genre = "history"
    elif any(w in attr_low for w in ("narrative", "autobiography", "douglass", "washington")):
        genre = "memoir"
    else:
        genre = "literary" if primary_skill in ("inference", "craft_and_perspective") else "nonfiction"

    has_spoiler = "gift of the magi" in cand.title.lower() and "pier-glass" in full_text
    return {
        "keep": True,
        "rejection_reason": "",
        "scores": {
            "engagement": 4,
            "self_contained": 3 if has_spoiler else 5,
            "register_fit": 5,
            "skill_fit": 4,
        },
        "has_spoiler_cliffhanger": has_spoiler,
        "recommended_band": rec_band,
        "recommended_skills": [primary_skill, secondary],
        "genre": genre,
        "topic_tag": re.sub(r"[^a-z0-9\s]", "", cand.title.lower()).strip()[:28] or "general reading",
        "skill_focus": f"Anchor 5 progressive {primary_skill} questions directly in concrete evidence from {cand.title}.",
        "notes": "Offline mock ranking based on deterministic heuristics.",
    }


def normalize_ranking_result(cand: ScreenedCandidate, raw: dict[str, Any]) -> dict[str, Any]:
    """Clamp and validate LLM ranker JSON against deterministic schema invariants."""
    scores_in = raw.get("scores") if isinstance(raw.get("scores"), dict) else {}
    scores: dict[str, int] = {}
    for k in ("engagement", "self_contained", "register_fit", "skill_fit"):
        try:
            val = int(round(float(scores_in.get(k, 3))))
        except (TypeError, ValueError):
            val = 3
        scores[k] = max(1, min(5, val))

    spoiler = bool(raw.get("has_spoiler_cliffhanger", False))
    avg_score = sum(scores.values()) / 4.0
    composite = round(avg_score - (0.75 if spoiler else 0.0), 3)

    # Strictly clamp recommended_band into deterministically validated matching_bands
    try:
        proposed_band = int(raw.get("recommended_band"))
    except (TypeError, ValueError):
        proposed_band = cand.preferred_band or cand.matching_bands[0]
    if proposed_band not in cand.matching_bands:
        # Pick closest valid band
        proposed_band = min(cand.matching_bands, key=lambda b: abs(b - proposed_band))

    raw_skills = raw.get("recommended_skills")
    skills: list[str] = []
    if isinstance(raw_skills, list):
        for s in raw_skills:
            s_clean = str(s).strip()
            if s_clean in CANONICAL_SKILLS and s_clean not in skills:
                skills.append(s_clean)
    if not skills:
        skills = [cand.preferred_skill or "main_idea"]

    genre = str(raw.get("genre", "")).strip().lower()
    if genre not in VALID_GENRES:
        genre = cand.genre_hint if cand.genre_hint in VALID_GENRES else "nonfiction"

    keep = bool(raw.get("keep", True))
    rej = str(raw.get("rejection_reason", "")).strip()
    if scores["register_fit"] <= 2 or scores["self_contained"] <= 2:
        keep = False
        if not rej:
            rej = "Failed minimum register_fit or self_contained threshold (<=2)."

    skill_focus = str(raw.get("skill_focus", "")).strip()
    if not skill_focus:
        skill_focus = f"Build 5 progressive {skills[0]} questions grounded strictly in {cand.title}."

    return {
        "candidate_id": cand.candidate_id,
        "title": cand.title,
        "attribution": cand.attribution,
        "source_url": cand.source_url,
        "license": cand.license,
        "author_key": cand.author_key,
        "word_count": cand.word_count,
        "fk_grade": cand.fk_grade,
        "matching_bands": list(cand.matching_bands),
        "passage": copy.deepcopy(cand.passage),
        "keep": keep,
        "rejection_reason": "" if keep else rej,
        "scores": scores,
        "composite_score": composite,
        "has_spoiler_cliffhanger": spoiler,
        "recommended_band": proposed_band,
        "recommended_skills": skills[:2],
        "genre": genre,
        "topic_tag": str(raw.get("topic_tag", "")).strip()[:48] or cand.title[:32],
        "skill_focus": skill_focus,
        "notes": str(raw.get("notes", "")).strip(),
    }


def rank_candidate(
    cand: ScreenedCandidate,
    client: LLMClient,
) -> tuple[dict[str, Any], int, int]:
    """Rank one screened candidate via xAI / LLM (or mock) and return (entry, tok_in, tok_out)."""
    if client.backend == "mock":
        raw = _mock_rank_candidate(cand)
        normalized = normalize_ranking_result(cand, raw)
        return normalized, max(1, cand.word_count * 2), 180

    user_payload = {
        "title": cand.title,
        "attribution": cand.attribution,
        "source_url": cand.source_url,
        "license": cand.license,
        "word_count": cand.word_count,
        "fk_grade": cand.fk_grade,
        "matching_bands": list(cand.matching_bands),
        "preferred_band_hint": cand.preferred_band,
        "preferred_skill_hint": cand.preferred_skill,
        "passage": cand.passage,
    }
    resp = client.call_json(
        RANKER_SYSTEM_PROMPT,
        json.dumps(user_payload, ensure_ascii=False),
        temperature=0.2,
        max_tokens=1024,
    )
    normalized = normalize_ranking_result(cand, resp.data)
    # Hard verbatim integrity assertion
    if normalized["passage"] != cand.passage:
        raise AssertionError("Invariant violated: passage mutated during ranking.")
    return normalized, resp.tokens_in, resp.tokens_out


def load_rank_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cache_path.is_file():
        return cache
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        cid = obj.get("candidate_id")
        if cid:
            cache[cid] = obj
    return cache


def append_rank_cache(cache_path: Path, entry: dict[str, Any], lock: threading.Lock) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with lock:
        with cache_path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def build_wave_manifest(
    ranked_entries: list[dict[str, Any]],
    *,
    wave: int = 1,
    bands: tuple[int, ...] = tuple(range(4, 13)),
    min_score: float = 3.25,
    manifest_name: str | None = None,
    locked_wave1_sources: list[dict[str, Any]] | None = None,
    priority_boost_ids: set[str] | None = None,
) -> tuple[dict[str, Any], dict[tuple[int, str], int]]:
    """Greedily fill (band, skill) slots for Wave 1 (1/cell) or Wave 2 (2/cell, or Rung 2 only when locked_wave1_sources is provided).

    Maximizes composite_score while enforcing:
      - Unique candidate_id across the whole manifest (and disjoint from locked_wave1_sources)
      - Author diversity within each band (prefers distinct authors)
      - Balanced genre mix (~4 nonfiction/science/history + ~2 literary/memoir/translation per 6-slot rung)
      - Byte-for-byte preservation of verbatim human passages and legal notices
    """
    rung2_only = bool(locked_wave1_sources) and wave == 2
    slots_per_cell = 1 if (wave == 1 or rung2_only) else 2
    target_literary_per_band = 2 * slots_per_cell
    eligible = [
        e for e in ranked_entries
        if e.get("keep") and float(e.get("composite_score", 0.0)) >= min_score
    ]

    used_ids: set[str] = set()
    used_urls: set[str] = set()
    used_titles: set[str] = set()
    band_authors: dict[int, set[str]] = {b: set() for b in bands}
    band_literary_count: dict[int, int] = {b: 0 for b in bands}
    band_slot_seq: dict[int, int] = {b: (6 if rung2_only else 0) for b in bands}
    cell_counts: dict[tuple[int, str], int] = {(b, s): 0 for b in bands for s in SKILL_ORDER}
    selected_sources: list[dict[str, Any]] = []
    boost_ids = priority_boost_ids or set()

    if locked_wave1_sources:
        for src in locked_wave1_sources:
            u = str(src.get("source_url", "")).strip().lower()
            t = normalize_title(str(src.get("title", ""))).lower()
            if u:
                used_urls.add(u)
            if t:
                used_titles.add(t)
            b = int(src.get("target_grade", 0) or 0)
            if b in band_authors:
                band_authors[b].add(extract_author_key(str(src.get("attribution", ""))))

    # Fill scarcest (band, skill) cells first so hard bands (4-6) get first pick
    # of candidates that fit multiple bands.
    def _candidate_pool_for(band: int, skill: str) -> list[dict[str, Any]]:
        pool: list[dict[str, Any]] = []
        for e in eligible:
            if e["candidate_id"] in used_ids:
                continue
            url_key = str(e.get("source_url", "")).strip().lower()
            title_key = normalize_title(str(e.get("title", ""))).lower()
            if (url_key and url_key in used_urls) or (title_key and title_key in used_titles):
                continue
            if band not in e.get("matching_bands", []):
                continue
            rec_skills = e.get("recommended_skills") or []
            if skill not in rec_skills:
                continue
            pool.append(e)
        return pool

    for rung_round in range(slots_per_cell):
        cells = [(b, s) for b in bands for s in SKILL_ORDER]
        cells.sort(key=lambda bs: (len(_candidate_pool_for(bs[0], bs[1])), bs[0], SKILL_ORDER.index(bs[1])))

        for band, skill in cells:
            pool = _candidate_pool_for(band, skill)
            if not pool:
                continue

            def _rank_key(e: dict[str, Any]) -> tuple[float, int, int, float]:
                score = float(e["composite_score"])
                is_primary_skill = 1 if (e.get("recommended_skills") or [""])[0] == skill else 0
                is_preferred_band = 1 if e.get("recommended_band") == band else 0
                new_author = 1 if e.get("author_key", "") not in band_authors[band] else 0
                is_lit = e.get("genre", "") in LITERARY_GENRES
                genre_bonus = 0.0
                if is_lit and band_literary_count[band] < target_literary_per_band:
                    genre_bonus = 0.25
                elif (not is_lit) and band_literary_count[band] >= target_literary_per_band:
                    genre_bonus = 0.15
                elif is_lit and band_literary_count[band] >= target_literary_per_band:
                    genre_bonus = -0.35
                theme_bonus = 0.35 if e["candidate_id"] in boost_ids else 0.0
                effective = (
                    score
                    + genre_bonus
                    + theme_bonus
                    + (0.20 * is_primary_skill)
                    + (0.15 * is_preferred_band)
                    + (0.25 * new_author)
                )
                return (effective, is_primary_skill, new_author, score)

            best = max(pool, key=_rank_key)
            used_ids.add(best["candidate_id"])
            used_urls.add(str(best.get("source_url", "")).strip().lower())
            used_titles.add(normalize_title(str(best.get("title", ""))).lower())
            band_authors[band].add(best.get("author_key", ""))
            if best.get("genre", "") in LITERARY_GENRES:
                band_literary_count[band] += 1
            band_slot_seq[band] += 1
            cell_counts[(band, skill)] += 1

            seq_num = 100 + band_slot_seq[band]  # 0101..0106 (Wave 1) / 0107..0112 (Wave 2)
            rung_num = 2 if rung2_only else (rung_round + 1)
            lesson_id = f"{skill}_band_{band}_{rung_num}_{seq_num:04d}"

            passage_copy = {k: normalize_display_text(v) for k, v in best["passage"].items()}
            errs, _, _ = validate_source_passage(
                passage_copy,
                band,
                attribution=best["attribution"],
                check_human_source=True,
            )
            if errs:
                raise AssertionError(f"Selected candidate {best['title']!r} failed Band {band} validation: {errs}")

            selected_sources.append({
                "lesson_id": lesson_id,
                "skill": skill,
                "target_grade": band,
                "band_label": f"Band {band}.{rung_num}",
                "title": normalize_title(best["title"]),
                "attribution": normalize_display_text(best["attribution"]),
                "source_url": best["source_url"],
                "license": normalize_display_text(best["license"]),
                "genre": best.get("genre", "nonfiction"),
                "topic_tag": best.get("topic_tag", ""),
                "skill_focus": best["skill_focus"],
                "passage": passage_copy,
            })

    selected_sources.sort(key=lambda s: (s["target_grade"], s["band_label"], SKILL_ORDER.index(s["skill"]), s["lesson_id"]))
    name = manifest_name or f"wave{wave}_human_sources"
    manifest = {
        "manifest_name": name,
        "description": (
            f"Wave {wave} verbatim human-written passages selected by tools/source_ranker.py "
            f"(Bands {min(bands)}-{max(bands)}, {len(selected_sources)} of {len(bands) * len(SKILL_ORDER) * slots_per_cell} slots filled). "
            "All passages are unaltered human prose with full legal attribution and license notices."
        ),
        "sources": selected_sources,
    }
    return manifest, cell_counts


def format_coverage_matrix(
    cell_counts: dict[tuple[int, str], int],
    *,
    bands: tuple[int, ...] = tuple(range(3, 13)),
    target_per_cell: int = 1,
) -> str:
    short_names = {
        "vocab": "voc",
        "main_idea": "mai",
        "inference": "inf",
        "text_structure": "str",
        "argument_evidence": "arg",
        "craft_and_perspective": "crf",
    }
    header = "Band | " + " | ".join(f"{short_names[s]:>3}" for s in SKILL_ORDER) + " | Total"
    sep = "-" * len(header)
    lines = [header, sep]
    grand_filled = 0
    grand_target = len(bands) * len(SKILL_ORDER) * target_per_cell
    for b in bands:
        row_vals = [cell_counts.get((b, s), 0) for s in SKILL_ORDER]
        row_sum = sum(row_vals)
        grand_filled += row_sum
        row_str = " | ".join(f"{v:>3}" for v in row_vals)
        lines.append(f"B{b:>2}  | {row_str} | {row_sum:>2}/{len(SKILL_ORDER) * target_per_cell}")
    lines.append(sep)
    lines.append(f"Total filled: {grand_filled}/{grand_target} slots (target {target_per_cell}/cell)")
    return "\n".join(lines)


def _parse_band_range(spec: str) -> tuple[int, ...]:
    if "-" in spec:
        lo_s, hi_s = spec.split("-", 1)
        return tuple(range(int(lo_s), int(hi_s) + 1))
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description="xAI-ready human source screener, LLM ranker, and Wave manifest builder")
    ap.add_argument("--candidates", nargs="*", default=[], help="Candidate JSON or JSONL file(s)")
    ap.add_argument("--cache", default="staging/ranked_sources.jsonl", help="Resumable JSONL cache of ranked candidates")
    ap.add_argument("--backend", default="xai", choices=["xai", "gemini", "openai-compat", "mock"])
    ap.add_argument("--model", default="", help="Model override (default: grok-4.3 for xai)")
    ap.add_argument("--base-url", default="", help="Base URL override for openai-compat/xai")
    ap.add_argument("--api-key", default="", help="API key override (defaults to XAI_API_KEY in .env)")
    ap.add_argument("--concurrency", type=int, default=4, help="Parallel ranking requests")
    ap.add_argument("--max-candidates", type=int, default=0, help="Cap newly ranked candidates per run (0 = no cap)")
    ap.add_argument("--check", action="store_true", help="Run live API health check and exit")
    ap.add_argument("--screen-only", action="store_true", help="Run $0 deterministic screening + token estimate only")
    ap.add_argument("--export-manifest", default="", help="Write selected Wave manifest JSON to this path")
    ap.add_argument("--wave", type=int, default=1, choices=[1, 2], help="1 = 54 slots (Bands 4-12, 1/cell), 2 = 108 slots (2/cell) or 54 Rung 2 slots with --lock-wave1")
    ap.add_argument("--lock-wave1", default="", help="Path to existing wave1_sources.json to exclude and export only fresh Rung 2 slots (0107..0112)")
    ap.add_argument("--bands", default="4-12", help="Band range to target (default: 4-12)")
    ap.add_argument("--min-score", type=float, default=3.25, help="Minimum composite score (1-5) for export")
    args = ap.parse_args()

    client = LLMClient(
        args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=0.2,
        max_tokens=1024,
    )

    if args.check:
        ok, msg = client.health_check()
        print(f"[{'OK' if ok else 'FAIL'}] {msg}")
        sys.exit(0 if ok else 1)

    bands = _parse_band_range(args.bands)
    cache_path = Path(args.cache)
    cache = load_rank_cache(cache_path)

    candidate_paths = [Path(p) for p in args.candidates]
    if not candidate_paths and not args.export_manifest:
        ap.error("Provide --candidates <file>... (or --check, or --export-manifest with an existing --cache).")

    screened: list[ScreenedCandidate] = []
    rejected: list[tuple[str, list[str]]] = []
    if candidate_paths:
        raw_records = load_candidate_records(candidate_paths)
        seen_cids: set[str] = set()
        for raw in raw_records:
            cand, errs = screen_candidate(raw)
            if cand is None:
                rejected.append((str(raw.get("title", "<untitled>")), errs))
            elif cand.candidate_id not in seen_cids:
                seen_cids.add(cand.candidate_id)
                screened.append(cand)

        print(f"Screened {len(raw_records)} candidate(s) ($0 deterministic gate): {len(screened)} valid, {len(rejected)} rejected")
        for title, errs in rejected[:15]:
            print(f"  [REJECT] {title}: {'; '.join(errs)}")
        if len(rejected) > 15:
            print(f"  ... and {len(rejected) - 15} more rejected")

        to_rank = [c for c in screened if c.candidate_id not in cache]
        est_in_tokens = sum(int(c.word_count * 1.45) + 450 for c in to_rank)
        est_out_tokens = len(to_rank) * 260
        print(
            f"Ranking queue: {len(to_rank)} new ({len(screened) - len(to_rank)} already cached in {cache_path}) "
            f"| est. ~{est_in_tokens:,} in / ~{est_out_tokens:,} out tokens via {client.backend}:{client.model}"
        )

        if args.screen_only:
            band_counts = {b: sum(1 for c in screened if b in c.matching_bands) for b in bands}
            print("Deterministic band fit counts (a candidate may fit >1 band):")
            print("  " + "  ".join(f"B{b}:{band_counts[b]}" for b in bands))
            return

        if args.max_candidates > 0:
            to_rank = to_rank[: args.max_candidates]

        if to_rank:
            lock = threading.Lock()
            t0 = time.perf_counter()
            tot_in = 0
            tot_out = 0
            errors_n = 0

            def _worker(cand: ScreenedCandidate) -> tuple[ScreenedCandidate, dict[str, Any] | None, int, int, str]:
                try:
                    entry, ti, to = rank_candidate(cand, client)
                    append_rank_cache(cache_path, entry, lock)
                    return cand, entry, ti, to, ""
                except Exception as exc:
                    return cand, None, 0, 0, str(exc)

            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                for idx, (cand, entry, ti, to, err) in enumerate(ex.map(_worker, to_rank), start=1):
                    if err or entry is None:
                        errors_n += 1
                        print(f"  [{idx:>3}/{len(to_rank)}] [ERR ] {cand.title}: {err}")
                    else:
                        cache[entry["candidate_id"]] = entry
                        tot_in += ti
                        tot_out += to
                        tag = "KEEP" if entry["keep"] else "DROP"
                        sp = " [SPOILER]" if entry["has_spoiler_cliffhanger"] else ""
                        print(
                            f"  [{idx:>3}/{len(to_rank)}] [{tag}] B{entry['recommended_band']:>2} "
                            f"{entry['recommended_skills'][0]:<21} score={entry['composite_score']:.2f} "
                            f"({entry['genre']}) {cand.title}{sp}"
                        )

            elapsed = time.perf_counter() - t0
            print(
                f"Ranking done in {elapsed:.1f}s | newly ranked={len(to_rank) - errors_n} errors={errors_n} "
                f"| tokens={tot_in:,} in / {tot_out:,} out"
            )

    if args.export_manifest:
        locked_sources: list[dict[str, Any]] | None = None
        if args.lock_wave1:
            locked_data = json.loads(Path(args.lock_wave1).read_text(encoding="utf-8"))
            locked_sources = list(locked_data.get("sources") or [])
        manifest, cell_counts = build_wave_manifest(
            list(cache.values()),
            wave=args.wave,
            bands=bands,
            min_score=args.min_score,
            locked_wave1_sources=locked_sources,
        )
        out_path = Path(args.export_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nExported Wave {args.wave} manifest -> {out_path} ({len(manifest['sources'])} sources)")
        target_per_cell = 1 if (args.wave == 1 or locked_sources) else 2
        print(format_coverage_matrix(cell_counts, bands=bands, target_per_cell=target_per_cell))


if __name__ == "__main__":
    main()
