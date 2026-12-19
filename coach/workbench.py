"""Deterministic ($0) passage segmentation, multi-segment clue matching, and vocab word marking.

Powers the Interactive Reading Workbench (Workstream A):
- Preserves 100% verbatim human-written prose (concatenating rendered spans reproduces exact text).
- Matches single-segment and multi-segment (`...`) target_clue strings to sentence and paragraph IDs.
- Supports 3-tier graduated scaffolding by reading band:
    * Bands 4-6  ("auto_highlight"):      Immediately highlight target_clue in place on Try 2.
    * Bands 7-9  ("paragraph_spotlight"): Spotlight target paragraph(s) + 2-click Spot the Line.
    * Bands 10-12 ("full_section_hunt"):  Full revealed passage on Click 1; narrow to paragraph on Click 1 miss.
- Extracts the target vocabulary word on `skill == "vocab"` items so the UI can lightly mark
  ONLY the word itself during Try 1 (never the surrounding context clue).
"""
from __future__ import annotations

import re
from typing import Any

# Common abbreviations that should not trigger a sentence break on their trailing period.
_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|Fig|No|Vol|Ch|Jan|Feb|Mar|Apr|Aug|Sept|Oct|Nov|Dec|U\.S|U\.K|A\.M|P\.M|a\.m|p\.m|Inc|Ltd|Co|Gov|Sen|Rep|Gen|Col|Capt|Lt|Sgt|Rev)\.|"
    r"\b[A-Z]\.)$"
)

# Candidate sentence boundary: terminal punctuation (+ optional closing quotes/brackets)
# followed by horizontal whitespace before the start of the next sentence.
_SENT_BOUNDARY_RE = re.compile(r'([.!?]["”’\'\)\]]*)([ \t]+)(?=["“‘\'\(\[\w])')

# Smart-quote / whitespace normalization for resilient matching without altering displayed prose.
_QUOTE_TRANSLATION = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2014": "-",
    "\u2013": "-",
    "\u00a0": " ",
})

# Patterns to extract the target vocabulary word/phrase from a vocab item's prompt.
# Avoid treating mid-word apostrophes (e.g., "she-wolf's") as opening single quotes.
_VOCAB_QUOTED_RE = re.compile(
    r'(?:^|[\s(])(?:"([^"\n]{2,60})"|“([^”\n]{2,60})”|\'([A-Za-z][A-Za-z0-9\s\u2019\'-]{1,50})\'|‘([^’\n]{2,60})’)'
)
_VOCAB_PROMPT_STOP = {
    "part 1",
    "part 2",
    "part 3",
    "part 4",
    "part 5",
    "all",
    "this",
    "that",
    "it",
    "because",
}


def scaffolding_tier_for_grade(target_grade: int | None) -> str:
    """Map target_grade (4..12) to the locked 3-tier Try-2 scaffolding mode."""
    grade = int(target_grade or 8)
    if grade <= 6:
        return "auto_highlight"
    if grade <= 9:
        return "paragraph_spotlight"
    return "full_section_hunt"


def split_paragraph_sentences(paragraph: str) -> list[dict[str, Any]]:
    """Split a single paragraph into exact, contiguous character-span sentences.

    Invariant: `"".join(s["text"] + s["sep"] for s in sentences) == paragraph`.
    """
    if not paragraph:
        return []

    cuts: list[tuple[int, int]] = []  # (sent_end, next_sent_start)
    for m in _SENT_BOUNDARY_RE.finditer(paragraph):
        end_idx = m.end(1)
        sep_end = m.end(2)
        prefix = paragraph[:end_idx]
        # Avoid splitting on abbreviations like "Dr." or "U.S." or single initials like "J."
        stripped_prefix = prefix.rstrip('"\'”’)]')
        if _ABBREV_RE.search(stripped_prefix):
            continue
        # Avoid splitting on ellipsis inside a sentence ("... and then")
        if stripped_prefix.endswith("..."):
            continue
        # Avoid splitting after a lone digit+period list marker like "1." unless long
        if re.search(r"(?:^|\s)\d+\.$", stripped_prefix):
            continue
        cuts.append((end_idx, sep_end))

    sentences: list[dict[str, Any]] = []
    cursor = 0
    for end_idx, next_start in cuts:
        sent_text = paragraph[cursor:end_idx]
        sep = paragraph[end_idx:next_start]
        if sent_text:
            sentences.append({
                "start": cursor,
                "end": end_idx,
                "text": sent_text,
                "sep": sep,
            })
        cursor = next_start

    if cursor < len(paragraph):
        sentences.append({
            "start": cursor,
            "end": len(paragraph),
            "text": paragraph[cursor:],
            "sep": "",
        })

    return sentences


def segment_passage_parts(revealed_passages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Structure revealed passage parts into paragraphs and clickable sentences.

    Each part produces:
      {
        "key": "part_1",
        "label": "Part 1",
        "paragraphs": [
          {
            "pid": "part_1:0",
            "index": 1,   # 1-based paragraph number within this part
            "sentences": [
              {"sid": "part_1:0:0", "text": "...", "sep": " ", "start": 0, "end": 42},
              ...
            ]
          },
          ...
        ]
      }
    """
    structured: list[dict[str, Any]] = []
    for part in revealed_passages:
        part_key = part["key"]
        raw_text = part["text"]
        raw_paras = re.split(r"\n\s*\n", raw_text)
        paragraphs: list[dict[str, Any]] = []
        p_num = 0
        for raw_para in raw_paras:
            if not raw_para.strip():
                continue
            pid = f"{part_key}:{p_num}"
            raw_sents = split_paragraph_sentences(raw_para)
            sents = [
                {
                    "sid": f"{pid}:{s_idx}",
                    "text": s["text"],
                    "sep": s["sep"],
                    "start": s["start"],
                    "end": s["end"],
                }
                for s_idx, s in enumerate(raw_sents)
            ]
            paragraphs.append({
                "pid": pid,
                "index": p_num + 1,
                "raw_text": raw_para,
                "sentences": sents,
            })
            p_num += 1
        structured.append({
            "key": part_key,
            "label": part["label"],
            "paragraphs": paragraphs,
        })
    return structured


def _normalize_with_index_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and normalize quotes/dashes, returning a map back to raw indices."""
    out_chars: list[str] = []
    idx_map: list[int] = []
    in_space = False
    for i, ch in enumerate(text):
        mapped = ch.translate(_QUOTE_TRANSLATION)
        if mapped.isspace():
            if not in_space and out_chars:
                out_chars.append(" ")
                idx_map.append(i)
                in_space = True
        else:
            out_chars.append(mapped.lower())
            idx_map.append(i)
            in_space = False
    if out_chars and out_chars[-1] == " ":
        out_chars.pop()
        idx_map.pop()
    return "".join(out_chars), idx_map


def split_clue_segments(target_clue: str) -> list[str]:
    """Split a target_clue on `...` or `…` into clean verbatim segments."""
    if not target_clue:
        return []
    parts = re.split(r"\s*(?:\.{3,}|…)\s*", target_clue.strip())
    return [p.strip() for p in parts if p.strip()]


def _find_span_in_text(haystack: str, needle: str) -> tuple[int, int] | None:
    """Find [start, end) character span of needle in haystack (exact first, then normalized)."""
    if not needle or not haystack:
        return None
    pos = haystack.find(needle)
    if pos >= 0:
        return pos, pos + len(needle)

    norm_h, h_map = _normalize_with_index_map(haystack)
    norm_n, _ = _normalize_with_index_map(needle)
    if not norm_n:
        return None
    npos = norm_h.find(norm_n)
    if npos >= 0:
        raw_start = h_map[npos]
        raw_end = h_map[min(len(h_map) - 1, npos + len(norm_n) - 1)] + 1
        return raw_start, raw_end
    return None


def _match_segment_to_paragraphs(
    segment: str,
    structured_parts: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Match a single clue segment to overlapping sentence IDs and paragraph IDs.

    First tries single-paragraph matching (handles ~99% of segments), then falls back
    to cross-paragraph matching within a part (handles clues spanning a paragraph break).
    """
    matched_sids: list[str] = []
    matched_pids: list[str] = []

    # 1. Exact or normalized match within a single paragraph
    for part in structured_parts:
        for para in part["paragraphs"]:
            span = _find_span_in_text(para["raw_text"], segment)
            if span is None:
                continue
            seg_start, seg_end = span
            hit_here = False
            for sent in para["sentences"]:
                # Require meaningful overlap (not just trailing whitespace)
                overlap_start = max(seg_start, sent["start"])
                overlap_end = min(seg_end, sent["end"])
                if overlap_end > overlap_start:
                    # Ignore tiny 1-2 char punctuation edge overlaps when the segment
                    # clearly starts/ends inside an adjacent sentence
                    overlap_len = overlap_end - overlap_start
                    if overlap_len >= min(4, seg_end - seg_start):
                        if sent["sid"] not in matched_sids:
                            matched_sids.append(sent["sid"])
                        hit_here = True
            if hit_here and para["pid"] not in matched_pids:
                matched_pids.append(para["pid"])
            if matched_sids:
                return matched_sids, matched_pids

    # 2. Cross-paragraph match within a part (e.g., segment spans a "\n\n" boundary)
    for part in structured_parts:
        combined_chunks: list[str] = []
        sent_ranges: list[tuple[int, int, str, str]] = []  # (start, end, sid, pid)
        offset = 0
        for p_idx, para in enumerate(part["paragraphs"]):
            if p_idx > 0:
                combined_chunks.append("\n\n")
                offset += 2
            combined_chunks.append(para["raw_text"])
            for sent in para["sentences"]:
                sent_ranges.append((offset + sent["start"], offset + sent["end"], sent["sid"], para["pid"]))
            offset += len(para["raw_text"])
        combined = "".join(combined_chunks)
        span = _find_span_in_text(combined, segment)
        if span is None:
            continue
        seg_start, seg_end = span
        for s_start, s_end, sid, pid in sent_ranges:
            overlap = min(seg_end, s_end) - max(seg_start, s_start)
            if overlap >= min(4, seg_end - seg_start):
                if sid not in matched_sids:
                    matched_sids.append(sid)
                if pid not in matched_pids:
                    matched_pids.append(pid)
        if matched_sids:
            return matched_sids, matched_pids

    # 3. Cross-part fallback (e.g., segment spans a part boundary on show_part="all")
    combined_chunks = []
    sent_ranges = []
    offset = 0
    for part in structured_parts:
        for para in part["paragraphs"]:
            if combined_chunks:
                combined_chunks.append("\n\n")
                offset += 2
            combined_chunks.append(para["raw_text"])
            for sent in para["sentences"]:
                sent_ranges.append((offset + sent["start"], offset + sent["end"], sent["sid"], para["pid"]))
            offset += len(para["raw_text"])
    combined = "".join(combined_chunks)
    span = _find_span_in_text(combined, segment)
    if span is not None:
        seg_start, seg_end = span
        for s_start, s_end, sid, pid in sent_ranges:
            overlap = min(seg_end, s_end) - max(seg_start, s_start)
            if overlap >= min(4, seg_end - seg_start):
                if sid not in matched_sids:
                    matched_sids.append(sid)
                if pid not in matched_pids:
                    matched_pids.append(pid)

    return matched_sids, matched_pids


def locate_clue_targets(
    target_clue: str,
    structured_parts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resolve all segments of `target_clue` to sentence IDs and paragraph IDs.

    Returns:
      {
        "sentence_ids": [...],      # ordered unique matching sentence IDs
        "paragraph_ids": [...],     # ordered unique matching paragraph IDs
        "segment_count": int,       # number of `...`-separated clue segments
        "segment_sentence_groups": [[sid, ...], ...],  # per-segment sentence IDs
      }
    """
    segments = split_clue_segments(target_clue)
    all_sids: list[str] = []
    all_pids: list[str] = []
    segment_groups: list[list[str]] = []

    for seg in segments:
        sids, pids = _match_segment_to_paragraphs(seg, structured_parts)
        if sids:
            segment_groups.append(sids)
        for sid in sids:
            if sid not in all_sids:
                all_sids.append(sid)
        for pid in pids:
            if pid not in all_pids:
                all_pids.append(pid)

    return {
        "sentence_ids": all_sids,
        "paragraph_ids": all_pids,
        "segment_count": len(segments),
        "segment_sentence_groups": segment_groups,
    }


def extract_vocab_target_word(prompt: str) -> str | None:
    """Extract the quoted target vocabulary word or short phrase from a vocab prompt."""
    if not prompt:
        return None
    # Collect all properly-delimited quoted candidates in order
    quoted_spans: list[tuple[int, str]] = []
    for m in _VOCAB_QUOTED_RE.finditer(prompt):
        raw = next((g for g in m.groups() if g is not None), "")
        cand = raw.strip().rstrip(".,;:?!")
        if cand and cand.lower() not in _VOCAB_PROMPT_STOP and 1 <= len(cand.split()) <= 7:
            quoted_spans.append((m.start(), cand))

    if not quoted_spans:
        return None

    # Prefer a quoted candidate preceded immediately by a vocab cue word ("word", "phrase", "meaning of", etc.)
    cue_re = re.compile(
        r"(?:word|phrase|term|verb|noun|adjective|expression|meaning\s+of|what\s+does|as|calling)\s*$",
        re.IGNORECASE,
    )
    for pos, cand in quoted_spans:
        prefix = prompt[max(0, pos - 30) : pos + 1]
        if cue_re.search(prefix):
            return cand

    # Otherwise return the first short quoted candidate (preferring <= 4 words)
    for _, cand in quoted_spans:
        if len(cand.split()) <= 4:
            return cand
    return quoted_spans[0][1]


def locate_vocab_target(
    *,
    skill: str,
    prompt: str,
    target_clue: str,
    structured_parts: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """For `skill == "vocab"` items, locate ONLY the target word/phrase inside the passage.

    Used on Try 1 (`ATTEMPT_1`) so students do not waste energy scanning a wall of text for
    one word while still reading the surrounding sentences to infer its meaning.
    Returns `{"word": str, "matches": [{"sid": str, "start": int, "end": int}]}` or None.
    """
    if skill != "vocab":
        return None
    word = extract_vocab_target_word(prompt)
    if not word:
        return None

    # First prefer sentences that belong to target_clue (ensures we mark the exact right occurrence
    # if the word appears multiple times in the passage!), then fall back to all revealed sentences.
    clue_info = locate_clue_targets(target_clue, structured_parts)
    preferred_sids = set(clue_info["sentence_ids"])

    # Build exact-word pattern (quote/apostrophe tolerant) + morphological suffix fallback for single words
    def _build_pattern(term: str, *, allow_suffix: bool = False) -> re.Pattern[str]:
        escaped = re.escape(term)
        escaped = escaped.replace("\\'", "['\u2019]").replace("\u2019", "['\u2019]")
        escaped = re.sub(r"(?:\\ )+", r"\\s+", escaped)
        suffix = r"[a-z]{0,4}" if allow_suffix and len(term.split()) == 1 and len(term) >= 4 else ""
        return re.compile(r"(?<!\w)" + escaped + suffix + r"(?!\w)", re.IGNORECASE)

    for allow_suffix in (False, True):
        word_pat = _build_pattern(word, allow_suffix=allow_suffix)
        preferred_hits: list[dict[str, Any]] = []
        fallback_hits: list[dict[str, Any]] = []

        for part in structured_parts:
            for para in part["paragraphs"]:
                for sent in para["sentences"]:
                    m = word_pat.search(sent["text"])
                    if not m:
                        continue
                    hit = {"sid": sent["sid"], "start": m.start(), "end": m.end()}
                    if sent["sid"] in preferred_sids:
                        preferred_hits.append(hit)
                    else:
                        fallback_hits.append(hit)

        hits = preferred_hits[:1] if preferred_hits else fallback_hits[:1]
        if hits:
            return {"word": word, "matches": hits}

    return None


def strip_internal_fields(structured_parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce a compact client-safe representation of structured parts (no internal raw_text)."""
    return [
        {
            "key": part["key"],
            "label": part["label"],
            "paragraphs": [
                {
                    "pid": para["pid"],
                    "index": para["index"],
                    "sentences": [
                        {"sid": s["sid"], "text": s["text"], "sep": s["sep"]}
                        for s in para["sentences"]
                    ],
                }
                for para in part["paragraphs"]
            ],
        }
        for part in structured_parts
    ]
