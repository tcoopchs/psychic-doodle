"""Canonical 6-skill taxonomy, band passage-length targets, and v5 lesson validator.

Every newly authored or selected lesson must satisfy these structural rules,
including the band-scaled passage word-count targets and Stage 2 deterministic
quality gates (readability band, Attempt-1 non-leakage, two-choice balance,
rubric specificity, and middle/high-school register) so middle- and high-school
students build real reading stamina as they climb the ladder.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grader import _grade_local_heuristic

SKILL_GUIDES_PATH = Path(__file__).resolve().parent / "skill_guides.json"


@functools.lru_cache(maxsize=1)
def load_skill_guides() -> dict[str, dict[str, Any]]:
    """Load the centralized 6-skill guide registry from coach/skill_guides.json."""
    return json.loads(SKILL_GUIDES_PATH.read_text(encoding="utf-8"))


def resolve_skill_guide(lesson: dict[str, Any]) -> dict[str, Any]:
    """Return a lesson's explicit skill_guide override or the shared canonical guide."""
    override = lesson.get("skill_guide")
    if isinstance(override, dict) and override:
        return override
    skill = str((lesson.get("meta") or {}).get("skill", ""))
    return load_skill_guides().get(skill, {})

CANONICAL_SKILLS: dict[str, str] = {
    "vocab": "Word Meaning in Context",
    "main_idea": "Central Idea & Summarizing",
    "inference": "Making Inferences",
    "text_structure": "Text Structure, Sequence & Cause-Effect",
    "argument_evidence": "Evaluating Claims & Evidence",
    "craft_and_perspective": "Author's Craft, Character & Perspective",
}

LEGACY_TO_CANONICAL_SKILL: dict[str, str] = {
    "vocab": "vocab",
    "main_idea": "main_idea",
    "inference": "inference",
    "text_structure": "text_structure",
    "process": "text_structure",
    "argument_evidence": "argument_evidence",
    "literary_text": "craft_and_perspective",
    "authors_craft": "craft_and_perspective",
    "craft_and_perspective": "craft_and_perspective",
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "for", "from",
    "in", "is", "it", "its", "of", "on", "or", "so", "that", "the", "their",
    "they", "this", "to", "was", "were", "with", "not", "no", "about", "into",
    "what", "why", "how", "when", "where", "which", "who", "does", "did", "do",
    "can", "could", "would", "should", "have", "has", "had", "more", "than",
}

# Elementary/grade-school phrasing forbidden in a middle/high-school tool.
ELEMENTARY_REGISTER_PATTERNS: tuple[str, ...] = (
    r"\bgood job,?\s+buddy\b",
    r"\bway to go,?\s+kiddo\b",
    r"\bgold star\b",
    r"\bsuper\s*star\b",
    r"\byou'?re such a smart\b",
    r"\bawesome sauce\b",
    r"\blittle friends\b",
    r"\bboys and girls\b",
    r"\bkiddos?\b",
    r"!!+",
)

# Stock LLM prose clichés flagged in newly authored passages.
AI_SLOP_PATTERNS: tuple[str, ...] = (
    r"\ba testament to\b",
    r"\btapestry of\b",
    r"\bdelve into\b",
    r"\bin today'?s fast-paced world\b",
    r"\bbeacon of hope\b",
    r"\blittle did (?:he|she|they) know\b",
    r"\bunbeknownst to\b",
    r"\bsymphony of\b",
    r"\bweight of the world\b",
)

# Visual/diagram references in item copy or rubrics that indicate a missing source figure
# when the referenced visual artifact does not actually appear in the text passage.
UNGROUNDED_VISUAL_PATTERNS: tuple[str, ...] = (
    r"\bfigure\s*\d+[a-z]?\b",
    r"\bfig\.\s*\d+[a-z]?\b",
    r"\bpanel\s+[a-d]\b",
    r"\b(?:the|this|that)\s+(?:diagram|bar\s+chart|bar\s+graph|line\s+graph|pie\s+chart|scatter\s*plot|infographic|caption)\b",
    r"\b(?:shown|drawn|depicted|illustrated|marked|plotted)\s+as\s+(?:a\s+|an\s+|the\s+)?(?:triangles?|circles?|dots?|squares?|bars?|arrows?|lines?|boxes?)\b",
    r"\b(?:pictured|depicted|plotted)\s+in\s+the\s+(?:figure|diagram|chart|graph|image|picture|photo)\b",
)


def find_ungrounded_visual_refs(item_text: str, passage_text: str) -> list[str]:
    """Return visual/diagram phrases in item copy/rubric that are absent from the passage."""
    passage_low = passage_text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for pat in UNGROUNDED_VISUAL_PATTERNS:
        for m in re.finditer(pat, item_text, re.IGNORECASE):
            phrase = m.group(0).strip()
            # Strip leading determiner ("the bar chart" -> "bar chart") before checking passage
            core = re.sub(r"^(?:the|this|that)\s+", "", phrase, flags=re.IGNORECASE).strip().lower()
            if core and core not in passage_low and phrase.lower() not in seen:
                seen.add(phrase.lower())
                found.append(phrase)
    return found


@dataclass(frozen=True)
class BandLengthSpec:
    band: int
    min_words: int
    target_words: int
    max_words: int
    recommended_parts: tuple[int, int]  # (min_parts, max_parts)
    fk_range: tuple[float, float] = (2.0, 16.0)  # Realistic Flesch-Kincaid grade envelope


# Flexible word-count guardrails and readability targets for verbatim human-written passages (Bands 3..12).
# min_words..max_words allow clean cuts at natural paragraph boundaries without altering human prose,
# while rejecting passages that are genuinely too short to support 5 rich questions or too long for one sitting.
BAND_WORD_TARGETS: dict[int, BandLengthSpec] = {
    3: BandLengthSpec(band=3, min_words=130, target_words=200, max_words=320, recommended_parts=(2, 4), fk_range=(2.0, 5.8)),
    4: BandLengthSpec(band=4, min_words=180, target_words=290, max_words=420, recommended_parts=(2, 4), fk_range=(2.8, 6.8)),
    5: BandLengthSpec(band=5, min_words=220, target_words=360, max_words=520, recommended_parts=(2, 4), fk_range=(3.5, 7.6)),
    6: BandLengthSpec(band=6, min_words=260, target_words=420, max_words=600, recommended_parts=(2, 4), fk_range=(4.5, 8.6)),
    7: BandLengthSpec(band=7, min_words=320, target_words=500, max_words=720, recommended_parts=(2, 5), fk_range=(5.5, 9.6)),
    8: BandLengthSpec(band=8, min_words=380, target_words=560, max_words=820, recommended_parts=(3, 5), fk_range=(6.2, 10.6)),
    9: BandLengthSpec(band=9, min_words=440, target_words=650, max_words=920, recommended_parts=(3, 5), fk_range=(7.2, 11.8)),
    10: BandLengthSpec(band=10, min_words=480, target_words=700, max_words=1000, recommended_parts=(3, 5), fk_range=(8.0, 12.8)),
    11: BandLengthSpec(band=11, min_words=520, target_words=780, max_words=1100, recommended_parts=(3, 5), fk_range=(8.8, 13.8)),
    12: BandLengthSpec(band=12, min_words=520, target_words=800, max_words=1200, recommended_parts=(3, 6), fk_range=(9.5, 15.0)),
}


def suggest_matching_bands(word_count: int, fk_grade: float) -> list[int]:
    """Return bands whose flexible length and FK/jargon envelopes fit a verbatim human passage."""
    matches: list[int] = []
    for band, spec in sorted(BAND_WORD_TARGETS.items()):
        if spec.min_words <= word_count <= spec.max_words and spec.fk_range[0] <= fk_grade <= spec.fk_range[1]:
            matches.append(band)
    return matches


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9'-]+", text))


def _estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    if w.endswith("es") or w.endswith("ed"):
        if not w.endswith(("ted", "ded", "ses", "zes", "ches", "shes")):
            w = w[:-2]
    elif w.endswith("e") and not w.endswith("le"):
        w = w[:-1]
    groups = re.findall(r"[aeiouy]+", w)
    return max(1, len(groups))


def compute_readability(text: str) -> dict[str, float]:
    """Pure-Python Flesch-Kincaid readability summary for deterministic gating."""
    words = re.findall(r"[A-Za-z0-9'-]+", text)
    word_count = len(words)
    if word_count == 0:
        return {"words": 0.0, "sentences": 0.0, "avg_sentence_len": 0.0, "fk_grade": 0.0}
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if re.search(r"[A-Za-z0-9]", s)]
    sent_count = max(1, len(sentences))
    syllables = sum(_estimate_syllables(w) for w in words)
    avg_sl = word_count / sent_count
    avg_syl = syllables / word_count
    fk = max(0.0, 0.39 * avg_sl + 11.8 * avg_syl - 15.59)
    return {
        "words": float(word_count),
        "sentences": float(sent_count),
        "avg_sentence_len": round(avg_sl, 2),
        "fk_grade": round(fk, 2),
    }


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _token_overlap(candidate: str, reference: str) -> float:
    ref_toks = _content_tokens(reference)
    cand_toks = _content_tokens(candidate)
    if not ref_toks or not cand_toks:
        return 0.0
    return len(cand_toks & ref_toks) / len(ref_toks)


def _find_pattern_hits(text: str, patterns: tuple[str, ...]) -> list[str]:
    lower = text.lower()
    hits: list[str] = []
    for pat in patterns:
        m = re.search(pat, lower)
        if m:
            hits.append(m.group(0))
    return hits


def _ordered_part_keys(passage: dict[str, Any]) -> list[str]:
    def _sort_key(k: str) -> tuple[int, str]:
        m = re.match(r"^part_(\d+)$", k)
        return (int(m.group(1)), k) if m else (9999, k)

    return sorted(passage.keys(), key=_sort_key)


def passage_word_count(lesson: dict[str, Any]) -> int:
    passage = lesson.get("passage", {})
    return count_words(" ".join(passage[k] for k in _ordered_part_keys(passage)))


def evaluate_passage_length(word_count: int, target_grade: int) -> tuple[str, BandLengthSpec | None]:
    spec = BAND_WORD_TARGETS.get(target_grade)
    if spec is None:
        return "unknown_band", None
    if word_count < spec.min_words:
        return "too_short", spec
    if word_count > spec.max_words:
        return "too_long", spec
    return "in_range", spec


def validate_source_passage(
    passage: dict[str, str],
    target_grade: int,
    *,
    attribution: str | None = None,
    check_human_source: bool = False,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Deterministic Stage 2A screener for verbatim human-written passages.

    Passages are NEVER rewritten or simplified to strip jargon. If a human source
    is outside the target band's flexible length or FK/jargon envelope, it is
    rejected cleanly so another source (or band) can be chosen.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(passage, dict) or not passage:
        return ["Passage must be a non-empty object mapping part_1..part_N to strings."], warnings, compute_readability("")

    keys = _ordered_part_keys(passage)
    expected_keys = [f"part_{i}" for i in range(1, len(keys) + 1)]
    if keys != expected_keys:
        errors.append(f"Passage keys must be contiguous {expected_keys}, got {keys}")

    parts: list[str] = []
    for k in keys:
        val = passage.get(k)
        if not isinstance(val, str) or count_words(val) < 35:
            errors.append(f"Passage {k} must be a substantive text block (>= 35 words)")
        else:
            parts.append(val.strip())

    full_text = "\n\n".join(parts)
    readability = compute_readability(full_text)
    wc = int(readability["words"])

    length_status, spec = evaluate_passage_length(wc, target_grade)
    if spec is None:
        errors.append(f"target_grade {target_grade} has no BandLengthSpec (expected 3..12)")
    else:
        if length_status != "in_range":
            errors.append(
                f"Band {target_grade} passage word count ({wc}w) is {length_status} "
                f"(allowed {spec.min_words}-{spec.max_words}w, target ~{spec.target_words}w)"
            )
        min_p, max_p = spec.recommended_parts
        if not (min_p <= len(keys) <= max_p):
            errors.append(
                f"Band {target_grade} requires {min_p}-{max_p} passage parts, got {len(keys)}"
            )
        lo_fk, hi_fk = spec.fk_range
        fk = readability["fk_grade"]
        if fk < lo_fk or fk > hi_fk:
            alt = suggest_matching_bands(wc, fk)
            hint = f" (fits Band(s) {alt})" if alt else ""
            errors.append(
                f"Band {target_grade} readability/jargon FK {fk:.1f} outside target range {lo_fk:.1f}-{hi_fk:.1f}{hint} — reject source rather than altering human text"
            )

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            si = set(re.findall(r"[a-z]+", parts[i].lower()))
            sj = set(re.findall(r"[a-z]+", parts[j].lower()))
            if si and sj and (len(si & sj) / min(len(si), len(sj))) >= 0.70:
                errors.append(f"Passage parts {i + 1} and {j + 1} overlap >= 70%")

    if check_human_source:
        attr = (attribution or "").strip()
        if not attr:
            errors.append("Missing human-source attribution")
        elif re.search(r"\b(?:original text (?:drafted|written) for|no external work|ai[- ]generated|mock dry-run)\b", attr, re.IGNORECASE):
            errors.append(f"Attribution looks synthetic rather than a verified human source: {attr!r}")

    return errors, warnings, readability


# Backward-compatible alias for older callers/tests
validate_passage_draft = validate_source_passage


@dataclass(frozen=True)
class ValidationReport:
    lesson_id: str
    word_count: int
    length_status: str
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    fk_grade: float = 0.0

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_v5_lesson(
    lesson: dict[str, Any],
    *,
    strict_length: bool = True,
    strict_quality: bool = False,
) -> ValidationReport:
    """Validate a compiled v5 lesson against schema, band-length, and Stage 2 quality rules.

    - strict_length=True enforces BAND_WORD_TARGETS unless meta.length_exception is set.
    - strict_quality=True promotes Stage 2 authoring linters (readability band, part count,
      monotonic show_part, Attempt-1 leakage, two-choice balance & key mix, offline grader
      rubric smoke checks, and HS/MS register / anti-slop checks) from warnings to errors.
    """
    errors: list[str] = []
    warnings: list[str] = []
    lesson_id = str(lesson.get("lesson_id", "<missing>"))

    def _quality_issue(msg: str) -> None:
        if strict_quality:
            errors.append(msg)
        else:
            warnings.append(msg)

    if lesson.get("schema_version") != 5:
        errors.append(f"Expected schema_version=5, got {lesson.get('schema_version')!r}")

    for dead_top in ("tutoring_instructions", "server_routes", "advance", "retry", "stopped"):
        if dead_top in lesson:
            errors.append(f"Legacy dead top-level field present: {dead_top!r}")

    meta = lesson.get("meta", {})
    skill = meta.get("skill")
    if skill not in CANONICAL_SKILLS:
        errors.append(f"meta.skill {skill!r} is not in canonical 6-skill set {sorted(CANONICAL_SKILLS)}")

    for req_meta in ("title", "skill_name", "target_grade", "band_label", "learning_goal", "skill_frame", "attribution"):
        if not meta.get(req_meta):
            errors.append(f"Missing meta.{req_meta}")

    # Skill guide completeness (resolved from optional per-lesson override or shared coach/skill_guides.json)
    sg = resolve_skill_guide(lesson)
    if not sg.get("heading") or not sg.get("summary") or not sg.get("checks") or not sg.get("worked_example"):
        errors.append("Incomplete skill_guide (needs heading, summary, checks, worked_example)")

    # Passage checks (word count, part structure, readability, non-duplication)
    passage = lesson.get("passage", {})
    if not passage:
        errors.append("Missing passage")
    part_keys = _ordered_part_keys(passage)
    expected_keys = [f"part_{i}" for i in range(1, len(part_keys) + 1)]
    if part_keys and part_keys != expected_keys:
        _quality_issue(f"Passage keys should be contiguous {expected_keys}, got {part_keys}")

    parts = [passage[k] for k in part_keys]
    full_passage = "\n\n".join(parts)
    readability = compute_readability(full_passage)
    wc = int(readability["words"])
    fk_grade = readability["fk_grade"]

    target_grade = meta.get("target_grade")
    length_status = "unknown_band"
    has_len_exc = bool(meta.get("length_exception"))
    if isinstance(target_grade, int):
        length_status, spec = evaluate_passage_length(wc, target_grade)
        if spec is None:
            errors.append(f"target_grade {target_grade} has no BandLengthSpec (expected 3..12)")
        else:
            if length_status != "in_range":
                msg = (
                    f"Band {target_grade} passage word count ({wc}w) is {length_status} "
                    f"(target {spec.min_words}-{spec.max_words}w, ideal ~{spec.target_words}w)"
                )
                if strict_length and not has_len_exc:
                    errors.append(msg)
                else:
                    warnings.append(msg)
            min_p, max_p = spec.recommended_parts
            if part_keys and not (min_p <= len(part_keys) <= max_p) and not has_len_exc:
                _quality_issue(
                    f"Band {target_grade} passage has {len(part_keys)} parts (recommended {min_p}-{max_p})"
                )
            lo_fk, hi_fk = spec.fk_range
            if full_passage and (fk_grade < lo_fk or fk_grade > hi_fk) and not has_len_exc:
                _quality_issue(
                    f"Band {target_grade} passage FK readability ({fk_grade:.1f}) outside {lo_fk:.1f}-{hi_fk:.1f}"
                )

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            si = set(re.findall(r"[a-z]+", parts[i].lower()))
            sj = set(re.findall(r"[a-z]+", parts[j].lower()))
            if si and sj and (len(si & sj) / min(len(si), len(sj))) >= 0.70:
                errors.append(f"Passage parts {i + 1} and {j + 1} overlap >= 70%")

    # Register & anti-slop scan across LLM-authored student-facing coaching copy
    # (Verbatim human-written passages are never flagged for AI clichés.)
    student_copy_chunks: list[str] = [
        str(meta.get("learning_goal", "")),
        str(meta.get("skill_frame", "")),
        str(sg.get("summary", "")),
    ]

    # Item checks
    items = lesson.get("items", [])
    if len(items) != 5:
        errors.append(f"Expected 5 items, got {len(items)}")

    correct_keys_seen: list[str] = []
    last_part_idx = -1
    shown_parts_so_far: set[str] = set()

    for idx, item in enumerate(items):
        iid = item.get("id", f"item_{idx + 1}")
        expected_id = f"q{idx + 1}"
        if iid != expected_id:
            _quality_issue(f"Item #{idx + 1} has id={iid!r}, expected {expected_id!r}")

        if item.get("type") != "short_answer":
            errors.append(f"Item {iid}: expected type='short_answer', got {item.get('type')!r} (no worksheet cloze)")
        if "tutor_only" in item:
            errors.append(f"Item {iid}: legacy tutor_only wrapper still present")
        show_part = item.get("show_part")
        if show_part != "all" and show_part not in passage:
            errors.append(f"Item {iid}: invalid show_part {show_part!r}")
        elif show_part == "all":
            shown_parts_so_far.update(part_keys)
        elif show_part in part_keys:
            p_idx = part_keys.index(show_part)
            if idx == 0 and part_keys and show_part != part_keys[0]:
                _quality_issue(
                    f"Item {iid}: first item show_part={show_part!r} skips {part_keys[0]!r}"
                )
            if p_idx < last_part_idx:
                _quality_issue(f"Item {iid}: show_part {show_part!r} moves backward after {part_keys[last_part_idx]!r}")
            last_part_idx = max(last_part_idx, p_idx)
            shown_parts_so_far.add(show_part)

        for req_field in ("prompt", "watch_for", "target_clue", "coaching_guidance"):
            if not item.get(req_field):
                errors.append(f"Item {iid}: missing {req_field}")

        # Verify target_clue is a verbatim substring of its passage (or revealed passage up to show_part)
        clue = str(item.get("target_clue", ""))
        if show_part == "all":
            haystack = full_passage
            revealed_haystack = full_passage
        elif show_part in part_keys:
            cutoff = part_keys.index(show_part) + 1
            haystack = "\n\n".join(passage[k] for k in part_keys[:cutoff])
            revealed_haystack = "\n\n".join(passage[k] for k in part_keys if k in shown_parts_so_far)
        else:
            haystack = ""
            revealed_haystack = ""
        if clue and haystack:
            segments = [seg.strip() for seg in clue.split("...") if seg.strip()]
            for seg in segments:
                if seg not in haystack:
                    errors.append(f"Item {iid}: target_clue segment not verbatim in {show_part}: {seg[:60]!r}")
                elif revealed_haystack and seg not in revealed_haystack:
                    _quality_issue(
                        f"Item {iid}: target_clue segment belongs to an unshown earlier part (shown so far: {sorted(shown_parts_so_far)}): {seg[:60]!r}"
                    )

        grading = item.get("grading", {})
        for dead in ("help", "if_they_say", "tell", "say_back"):
            if dead in grading:
                errors.append(f"Item {iid}: legacy dead grading field {dead!r}")
        for req_g in ("core_idea", "confirm", "miss_explanation"):
            if not grading.get(req_g):
                errors.append(f"Item {iid}: missing grading.{req_g}")
        for nr in grading.get("not_required", []):
            if not isinstance(nr, str) or len(nr) < 4:
                errors.append(f"Item {iid}: suspicious short not_required entry {nr!r} (possible char-split)")

        core_idea = str(grading.get("core_idea", ""))
        watch_for = str(item.get("watch_for", ""))
        accept_ideas = grading.get("accept_ideas") or []
        key_concepts = grading.get("key_concepts") or []
        true_off_target = grading.get("true_off_target_examples") or []
        require_both = bool(grading.get("require_both_parts", False))

        # Stage 2 quality checks on rubric & non-leakage
        if len(accept_ideas) < 2:
            _quality_issue(f"Item {iid}: grading.accept_ideas should include at least 2 paraphrased answers")
        if not key_concepts:
            _quality_issue(f"Item {iid}: grading.key_concepts is empty")
        elif require_both and len(key_concepts) < 2:
            _quality_issue(f"Item {iid}: require_both_parts=true requires at least 2 key_concepts groups")
        if not true_off_target:
            _quality_issue(f"Item {iid}: grading.true_off_target_examples should include at least 1 real-detail distractor")

        # Attempt-1 leakage check on watch_for and key_concepts labels
        core_tok_count = len(_content_tokens(core_idea))
        if core_tok_count >= 5 and _token_overlap(watch_for, core_idea) >= 0.70:
            _quality_issue(f"Item {iid}: watch_for overlaps >= 70% with core_idea (possible Attempt-1 leak)")
        for kc_idx, kc in enumerate(key_concepts):
            if isinstance(kc, dict):
                lbl = str(kc.get("label", ""))
                terms = kc.get("terms") or []
                if not terms:
                    _quality_issue(f"Item {iid}: key_concepts[{kc_idx}] has empty terms list")
                if core_tok_count >= 6 and _token_overlap(lbl, core_idea) >= 0.75:
                    _quality_issue(
                        f"Item {iid}: key_concepts[{kc_idx}].label leaks core_idea ({lbl[:60]!r})"
                    )

        # Two-choices completeness & balance
        tc = item.get("two_choices") or {}
        opts = tc.get("options", [])
        keys = [o.get("key") for o in opts]
        if keys != ["A", "B"] or tc.get("correct_key") not in ("A", "B"):
            errors.append(f"Item {iid}: invalid two_choices options/correct_key")
        else:
            correct_keys_seen.append(tc["correct_key"])
            text_a = str(opts[0].get("text", "")).strip()
            text_b = str(opts[1].get("text", "")).strip()
            if not text_a or not text_b or text_a.lower() == text_b.lower():
                errors.append(f"Item {iid}: two_choices options A and B must be distinct non-empty strings")
            else:
                wa, wb = count_words(text_a), count_words(text_b)
                if max(wa, wb) >= 8 and (max(wa, wb) / max(1, min(wa, wb))) > 2.2:
                    _quality_issue(
                        f"Item {iid}: two_choices option lengths are unbalanced ({wa}w vs {wb}w; ratio > 2.2)"
                    )
        if not tc.get("prompt") or not tc.get("why_right") or not tc.get("why_wrong"):
            errors.append(f"Item {iid}: incomplete two_choices copy")

        # Offline heuristic grader smoke test (zero LLM cost)
        if core_idea and key_concepts and grading.get("confirm"):
            v_core, _, _, _ = _grade_local_heuristic(grading, core_idea, 1)
            if v_core != "correct":
                _quality_issue(
                    f"Item {iid}: local heuristic did not grade core_idea as 'correct' (got {v_core!r}; widen key_concepts.terms)"
                )
            v_decoy, _, _, _ = _grade_local_heuristic(
                grading,
                "The author wrote an interesting paragraph with several details about the topic.",
                1,
            )
            if v_decoy == "correct":
                _quality_issue(
                    f"Item {iid}: generic non-answer passed local heuristic as 'correct' (tighten overly broad key_concepts.terms)"
                )
            if not require_both and keys == ["A", "B"] and tc.get("correct_key") in ("A", "B"):
                wrong_opt = next((o["text"] for o in opts if o["key"] != tc["correct_key"]), "")
                if wrong_opt:
                    v_wrong, _, _, _ = _grade_local_heuristic(grading, wrong_opt, 1)
                    if v_wrong == "correct":
                        _quality_issue(
                            f"Item {iid}: wrong two_choices distractor passed local heuristic as 'correct' (key_concepts.terms too broad)"
                        )

        # Ungrounded visual/diagram reference check (catches missing-figure hallucinations)
        item_copy_for_visual = "\n".join(
            [
                str(item.get("prompt", "")),
                watch_for,
                str(item.get("coaching_guidance", "")),
                core_idea,
                str(grading.get("confirm", "")),
                str(grading.get("miss_explanation", "")),
                *(str(a) for a in accept_ideas),
                str(tc.get("prompt", "")),
                str(tc.get("why_right", "")),
                str(tc.get("why_wrong", "")),
                *(str(o.get("text", "")) for o in opts if isinstance(o, dict)),
            ]
        )
        visual_hits = find_ungrounded_visual_refs(item_copy_for_visual, full_passage)
        if visual_hits:
            _quality_issue(
                f"Item {iid}: references visual/figure detail absent from passage: {visual_hits}"
            )

        student_copy_chunks.extend(
            [
                str(item.get("prompt", "")),
                watch_for,
                str(grading.get("confirm", "")),
                str(grading.get("miss_explanation", "")),
                str(tc.get("prompt", "")),
                str(tc.get("why_right", "")),
                str(tc.get("why_wrong", "")),
            ]
        )

    if len(correct_keys_seen) == 5 and len(set(correct_keys_seen)) == 1:
        _quality_issue(
            f"All 5 items use the same two_choices.correct_key ({correct_keys_seen[0]!r}); mix A and B"
        )

    reg_hits = _find_pattern_hits("\n".join(student_copy_chunks), ELEMENTARY_REGISTER_PATTERNS)
    if reg_hits:
        _quality_issue(f"Lesson contains elementary/patronizing register phrasing: {reg_hits}")

    return ValidationReport(
        lesson_id=lesson_id,
        word_count=wc,
        length_status=length_status,
        errors=tuple(errors),
        warnings=tuple(warnings),
        fk_grade=fk_grade,
    )


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Validate compiled v5 lessons against 6-skill & band-length schema")
    ap.add_argument("target", nargs="?", default="lessons", help="Lesson file or directory (default: lessons)")
    ap.add_argument("--no-strict-length", action="store_true", help="Treat band length mismatches as warnings")
    ap.add_argument("--strict-quality", action="store_true", help="Promote Stage 2 quality linters to errors")
    args = ap.parse_args()

    target = Path(args.target)
    paths = [target] if target.is_file() else sorted(target.glob("*.json"))
    failed = 0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "schema_version" not in data:
            continue
        rep = validate_v5_lesson(
            data,
            strict_length=not args.no_strict_length,
            strict_quality=args.strict_quality,
        )
        cloze_up = sum(1 for it in data.get("items", []) if it.get("upgraded_from_cloze"))
        skill = data.get("meta", {}).get("skill", "?")
        band = data.get("meta", {}).get("target_grade", "?")
        status = "OK  " if rep.ok else "FAIL"
        print(
            f"  [{status}] {path.name:<44} skill={skill:<21} B{str(band):>2}  "
            f"{rep.word_count:>3}w FK{rep.fk_grade:>4.1f} ({rep.length_status:<9}) cloze_up={cloze_up}"
        )
        for err in rep.errors:
            print(f"         ERROR: {err}")
        for warn in rep.warnings:
            print(f"         WARN : {warn}")
        if not rep.ok:
            failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
