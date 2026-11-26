"""Canonical 6-skill taxonomy, band passage-length targets, and v5 lesson validator.

Every newly authored or selected lesson must satisfy these structural rules,
including the band-scaled passage word-count targets so middle- and high-school
students build real reading stamina as they climb the ladder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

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


@dataclass(frozen=True)
class BandLengthSpec:
    band: int
    min_words: int
    target_words: int
    max_words: int
    recommended_parts: tuple[int, int]  # (min_parts, max_parts)


# Structural word-count targets for future lesson authoring/selection (Bands 3..12).
BAND_WORD_TARGETS: dict[int, BandLengthSpec] = {
    3: BandLengthSpec(band=3, min_words=150, target_words=200, max_words=260, recommended_parts=(2, 3)),
    4: BandLengthSpec(band=4, min_words=220, target_words=290, max_words=360, recommended_parts=(2, 3)),
    5: BandLengthSpec(band=5, min_words=280, target_words=360, max_words=450, recommended_parts=(3, 3)),
    6: BandLengthSpec(band=6, min_words=340, target_words=420, max_words=500, recommended_parts=(3, 3)),
    7: BandLengthSpec(band=7, min_words=420, target_words=500, max_words=600, recommended_parts=(3, 4)),
    8: BandLengthSpec(band=8, min_words=480, target_words=560, max_words=650, recommended_parts=(3, 4)),
    9: BandLengthSpec(band=9, min_words=550, target_words=650, max_words=750, recommended_parts=(3, 4)),
    10: BandLengthSpec(band=10, min_words=600, target_words=700, max_words=800, recommended_parts=(3, 4)),
    11: BandLengthSpec(band=11, min_words=680, target_words=780, max_words=900, recommended_parts=(4, 5)),
    12: BandLengthSpec(band=12, min_words=650, target_words=800, max_words=950, recommended_parts=(4, 5)),
}


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9'-]+", text))


def passage_word_count(lesson: dict[str, Any]) -> int:
    passage = lesson.get("passage", {})
    return count_words(" ".join(passage[k] for k in sorted(passage.keys())))


def evaluate_passage_length(word_count: int, target_grade: int) -> tuple[str, BandLengthSpec | None]:
    spec = BAND_WORD_TARGETS.get(target_grade)
    if spec is None:
        return "unknown_band", None
    if word_count < spec.min_words:
        return "too_short", spec
    if word_count > spec.max_words:
        return "too_long", spec
    return "in_range", spec


@dataclass(frozen=True)
class ValidationReport:
    lesson_id: str
    word_count: int
    length_status: str
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def validate_v5_lesson(lesson: dict[str, Any], *, strict_length: bool = True) -> ValidationReport:
    """Validate a compiled v5 lesson against all pedagogy, schema, and band-length rules."""
    errors: list[str] = []
    warnings: list[str] = []
    lesson_id = str(lesson.get("lesson_id", "<missing>"))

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

    # Skill guide completeness
    sg = lesson.get("skill_guide") or {}
    if not sg.get("heading") or not sg.get("summary") or not sg.get("checks") or not sg.get("worked_example"):
        errors.append("Incomplete skill_guide (needs heading, summary, checks, worked_example)")

    # Passage checks (word count + non-duplication)
    passage = lesson.get("passage", {})
    if not passage:
        errors.append("Missing passage")
    parts = [passage[k] for k in sorted(passage.keys())]
    full_passage = "\n\n".join(parts)
    wc = count_words(full_passage)

    target_grade = meta.get("target_grade")
    length_status = "unknown_band"
    if isinstance(target_grade, int):
        length_status, spec = evaluate_passage_length(wc, target_grade)
        if spec is None:
            errors.append(f"target_grade {target_grade} has no BandLengthSpec (expected 3..12)")
        elif length_status != "in_range":
            msg = (
                f"Band {target_grade} passage word count ({wc}w) is {length_status} "
                f"(target {spec.min_words}-{spec.max_words}w, ideal ~{spec.target_words}w)"
            )
            if strict_length and not meta.get("length_exception"):
                errors.append(msg)
            else:
                warnings.append(msg)

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            si = set(re.findall(r"[a-z]+", parts[i].lower()))
            sj = set(re.findall(r"[a-z]+", parts[j].lower()))
            if si and sj and (len(si & sj) / min(len(si), len(sj))) >= 0.70:
                errors.append(f"Passage parts {i + 1} and {j + 1} overlap >= 70%")

    # Item checks
    items = lesson.get("items", [])
    if len(items) != 5:
        errors.append(f"Expected 5 items, got {len(items)}")

    for item in items:
        iid = item.get("id", "?")
        if item.get("type") != "short_answer":
            errors.append(f"Item {iid}: expected type='short_answer', got {item.get('type')!r} (no worksheet cloze)")
        if "tutor_only" in item:
            errors.append(f"Item {iid}: legacy tutor_only wrapper still present")
        show_part = item.get("show_part")
        if show_part != "all" and show_part not in passage:
            errors.append(f"Item {iid}: invalid show_part {show_part!r}")

        for req_field in ("prompt", "watch_for", "target_clue", "coaching_guidance"):
            if not item.get(req_field):
                errors.append(f"Item {iid}: missing {req_field}")

        # Verify target_clue is a verbatim substring of its passage (or full passage when show_part == 'all')
        clue = str(item.get("target_clue", ""))
        haystack = full_passage if show_part == "all" else passage.get(show_part, "")
        if clue:
            segments = [seg.strip() for seg in clue.split("...") if seg.strip()]
            for seg in segments:
                if seg not in haystack:
                    errors.append(f"Item {iid}: target_clue segment not verbatim in {show_part}: {seg[:60]!r}")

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

        tc = item.get("two_choices") or {}
        opts = tc.get("options", [])
        keys = [o.get("key") for o in opts]
        if keys != ["A", "B"] or tc.get("correct_key") not in ("A", "B"):
            errors.append(f"Item {iid}: invalid two_choices options/correct_key")
        if not tc.get("prompt") or not tc.get("why_right") or not tc.get("why_wrong"):
            errors.append(f"Item {iid}: incomplete two_choices copy")

    return ValidationReport(
        lesson_id=lesson_id,
        word_count=wc,
        length_status=length_status,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Validate compiled v5 lessons against 6-skill & band-length schema")
    ap.add_argument("target", nargs="?", default="lessons", help="Lesson file or directory (default: lessons)")
    ap.add_argument("--no-strict-length", action="store_true", help="Treat band length mismatches as warnings")
    args = ap.parse_args()

    target = Path(args.target)
    paths = [target] if target.is_file() else sorted(target.glob("*.json"))
    failed = 0
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        rep = validate_v5_lesson(data, strict_length=not args.no_strict_length)
        cloze_up = sum(1 for it in data.get("items", []) if it.get("upgraded_from_cloze"))
        skill = data.get("meta", {}).get("skill", "?")
        band = data.get("meta", {}).get("target_grade", "?")
        status = "OK  " if rep.ok else "FAIL"
        print(
            f"  [{status}] {path.name:<44} skill={skill:<21} B{str(band):>2}  "
            f"{rep.word_count:>3}w ({rep.length_status:<9}) cloze_up={cloze_up}"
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
