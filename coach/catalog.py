"""Local-disk multi-lesson catalog loader & band/rung router (pure Python stdlib).

Loads all v5 lesson JSON files from `LESSONS_DIR` (default: `<repo>/lessons`),
separates production Wave 1/2 progression rungs (`*_0101`..`*_0112`, 6 per band
in Wave 1 -> 12 per band in Wave 2) from legacy exemplar demos (`_0001`/`_demo`),
and resolves `(band, seq)` progression slots deterministically.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import CANONICAL_SKILLS, count_words, validate_v5_lesson

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LESSONS_DIR = REPO_ROOT / "lessons"

# Matches Wave 1/2 progression lesson IDs like `vocab_band_6_1_0102` -> band=6, seq=2
RUNG_LESSON_RE = re.compile(r"_band_(\d+)_\d+_01(\d{2})$")


def default_lessons_dir() -> Path:
    raw = os.environ.get("LESSONS_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else DEFAULT_LESSONS_DIR


def parse_rung_seq(lesson_id: str) -> int | None:
    """Return 1-based rung sequence (1..12) for Wave 1/2 lessons, or None for legacy demos."""
    m = RUNG_LESSON_RE.search(lesson_id)
    if not m:
        return None
    seq = int(m.group(2))
    return seq if 1 <= seq <= 12 else None


@dataclass(frozen=True)
class CatalogEntry:
    lesson_id: str
    path: Path
    title: str
    skill: str
    skill_name: str
    target_grade: int
    band_label: str
    learning_goal: str
    skill_frame: str
    attribution: str
    license: str
    word_count: int
    part_count: int
    item_count: int
    is_legacy: bool
    rung_seq: int | None
    lesson: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        """Public JSON-safe summary (never leaks rubrics, clues, or answer keys)."""
        return {
            "lesson_id": self.lesson_id,
            "title": self.title,
            "skill": self.skill,
            "skill_name": self.skill_name,
            "target_grade": self.target_grade,
            "band_label": self.band_label,
            "learning_goal": self.learning_goal,
            "skill_frame": self.skill_frame,
            "attribution": self.attribution,
            "license": self.license,
            "word_count": self.word_count,
            "part_count": self.part_count,
            "item_count": self.item_count,
            "is_legacy": self.is_legacy,
            "rung_seq": self.rung_seq,
        }


class LessonCatalog:
    """In-memory read-only catalog loaded from local disk at server startup."""

    def __init__(
        self,
        entries: list[CatalogEntry],
        *,
        lessons_dir: Path,
        load_warnings: list[str] | None = None,
    ):
        self.lessons_dir = lessons_dir
        self.load_warnings: list[str] = list(load_warnings or [])
        self._by_id: dict[str, CatalogEntry] = {}
        self._rungs: dict[int, dict[int, CatalogEntry]] = {}
        self._by_band: dict[int, list[CatalogEntry]] = {}
        self._starting_by_band_skill: dict[tuple[int, str], CatalogEntry] = {}

        for entry in sorted(entries, key=lambda e: (e.target_grade, e.is_legacy, e.rung_seq or 999, e.lesson_id)):
            self._by_id[entry.lesson_id] = entry
            self._by_band.setdefault(entry.target_grade, []).append(entry)
            if not entry.is_legacy and entry.rung_seq is not None:
                self._rungs.setdefault(entry.target_grade, {})[entry.rung_seq] = entry
                self._starting_by_band_skill.setdefault((entry.target_grade, entry.skill), entry)
        self._starting_ids: frozenset[str] = frozenset(
            e.lesson_id for e in self._starting_by_band_skill.values()
        )

    @classmethod
    def from_dir(
        cls,
        lessons_dir: Path | str | None = None,
        *,
        validate: bool = True,
        strict_fail: bool = False,
    ) -> "LessonCatalog":
        base = Path(lessons_dir) if lessons_dir is not None else default_lessons_dir()
        if not base.is_dir():
            raise FileNotFoundError(f"Lessons directory not found: {base}")

        entries: list[CatalogEntry] = []
        warnings: list[str] = []
        for path in sorted(base.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if validate:
                rep = validate_v5_lesson(data, strict_length=False, strict_quality=False)
                if not rep.ok:
                    msg = f"{path.name}: {'; '.join(rep.errors)}"
                    if strict_fail:
                        raise ValueError(f"Invalid lesson in catalog: {msg}")
                    warnings.append(msg)
                    continue
            meta = data["meta"]
            lid = str(data["lesson_id"])
            rung_seq = parse_rung_seq(lid)
            passage = data.get("passage", {})
            wc = sum(count_words(v) for v in passage.values() if isinstance(v, str))
            entries.append(
                CatalogEntry(
                    lesson_id=lid,
                    path=path,
                    title=str(meta["title"]),
                    skill=str(meta["skill"]),
                    skill_name=str(meta.get("skill_name") or CANONICAL_SKILLS.get(meta["skill"], meta["skill"])),
                    target_grade=int(meta["target_grade"]),
                    band_label=str(meta.get("band_label") or f"Band {meta['target_grade']}.1"),
                    learning_goal=str(meta.get("learning_goal", "")),
                    skill_frame=str(meta.get("skill_frame", "")),
                    attribution=str(meta.get("attribution", "")),
                    license=str(meta.get("license", "")),
                    word_count=wc,
                    part_count=len(passage),
                    item_count=len(data.get("items", [])),
                    is_legacy=rung_seq is None,
                    rung_seq=rung_seq,
                    lesson=data,
                )
            )
        if not entries:
            raise ValueError(f"No valid v5 lessons loaded from {base}")
        return cls(entries, lessons_dir=base, load_warnings=warnings)

    @property
    def total_count(self) -> int:
        return len(self._by_id)

    @property
    def rung_count(self) -> int:
        return sum(len(slots) for slots in self._rungs.values())

    @property
    def legacy_count(self) -> int:
        return self.total_count - self.rung_count

    @property
    def min_band(self) -> int:
        bands = self.bands(include_legacy=False) or self.bands(include_legacy=True)
        return min(bands) if bands else 4

    @property
    def max_band(self) -> int:
        bands = self.bands(include_legacy=False) or self.bands(include_legacy=True)
        return max(bands) if bands else 12

    def bands(self, *, include_legacy: bool = False) -> list[int]:
        if include_legacy:
            return sorted(self._by_band.keys())
        return sorted(self._rungs.keys())

    def get_entry(self, lesson_id: str) -> CatalogEntry:
        if lesson_id not in self._by_id:
            raise KeyError(f"Unknown lesson_id: {lesson_id!r}")
        return self._by_id[lesson_id]

    def get(self, lesson_id: str) -> dict[str, Any]:
        return self.get_entry(lesson_id).lesson

    def starting_lesson_ids(self) -> frozenset[str]:
        """IDs of the 1st (lowest rung_seq) lesson for each (band, skill) pair."""
        return self._starting_ids

    def is_starting_lesson(self, lesson_id: str) -> bool:
        """Return True if lesson_id is the first lesson for its (band, skill) pair."""
        return lesson_id in self._starting_ids

    def rung_length_for_band(self, band: int) -> int:
        slots = self._rungs.get(band)
        if slots:
            return len(slots)
        return 6

    def lesson_for_slot(self, band: int, seq: int = 1) -> CatalogEntry:
        """Resolve a progression `(band, seq)` slot to its exact lesson entry."""
        slots = self._rungs.get(band)
        if slots:
            if seq in slots:
                return slots[seq]
            ordered = [slots[k] for k in sorted(slots.keys())]
            return ordered[(max(1, seq) - 1) % len(ordered)]
        # Fallback if a band only has legacy lessons (e.g., synthetic test catalog)
        band_entries = self._by_band.get(band)
        if band_entries:
            return band_entries[(max(1, seq) - 1) % len(band_entries)]
        raise KeyError(f"No lessons available for Band {band}")

    def next_lesson_for_carry(
        self,
        *,
        band: int,
        seq: int,
        skills: str = "------",
        preferred_skill: str | None = None,
        completed_lesson_id: str | None = None,
        completed_seq: int | None = None,
    ) -> CatalogEntry:
        """Skill-aware lesson picker for a band rung.

        Priority:
          1. If `preferred_skill` is set (e.g., isolated skill bottleneck), pick a fresh lesson
             (preferring Rung 2 / different lesson_id) for that skill at `band`.
          2. If the 6-skill health vector is active (`skills != '------'`), rotate into unseen
             skills ('-') in Rung 1 first (wrapping past `completed_seq` so starting mid-rung
             still visits all 6 skills cleanly).
          3. Once all 6 skills have been seen, prioritize Rung-2 practice on any frustrated ('0')
             or instructional ('m') skill different from `completed_lesson_id`.
          4. Fallback cleanly to `lesson_for_slot(band, seq)`.
        """
        from .progression import EMPTY_SKILL_VECTOR, SKILL_VECTOR_ORDER

        slots = self._rungs.get(band)
        if not slots:
            return self.lesson_for_slot(band, seq)

        ordered = [slots[k] for k in sorted(slots.keys())]

        def _pick_for_skill(target_skill: str, *, prefer_rung2: bool = False) -> CatalogEntry | None:
            matches = [e for e in ordered if e.skill == target_skill]
            if not matches:
                return None
            if prefer_rung2:
                diff = [e for e in reversed(matches) if e.lesson_id != completed_lesson_id]
                if diff:
                    return diff[0]
            diff = [e for e in matches if e.lesson_id != completed_lesson_id]
            return diff[0] if diff else matches[0]

        # 1. Explicit bottleneck / preferred skill target
        if preferred_skill:
            picked = _pick_for_skill(preferred_skill, prefer_rung2=True)
            if picked is not None:
                return picked

        # 2. Active 6-skill vector routing
        if skills and len(skills) == len(SKILL_VECTOR_ORDER) and skills != EMPTY_SKILL_VECTOR:
            unseen = {sk for i, sk in enumerate(SKILL_VECTOR_ORDER) if skills[i] == "-"}
            if unseen:
                # Pick lowest rung_seq per unseen skill; prefer the next slot after completed_seq, wrapping around
                first_for_unseen: list[CatalogEntry] = []
                seen_sk: set[str] = set()
                for e in ordered:
                    if e.skill in unseen and e.skill not in seen_sk and e.lesson_id != completed_lesson_id:
                        first_for_unseen.append(e)
                        seen_sk.add(e.skill)
                if first_for_unseen:
                    anchor = completed_seq or 0
                    after = [e for e in first_for_unseen if (e.rung_seq or 0) > anchor]
                    return after[0] if after else first_for_unseen[0]

            # All 6 skills seen: target any '0' skill first, then 'm' skill (preferring Rung 2)
            for status_target in ("0", "m"):
                for i, sk in enumerate(SKILL_VECTOR_ORDER):
                    if skills[i] == status_target:
                        picked = _pick_for_skill(sk, prefer_rung2=True)
                        if picked is not None and picked.lesson_id != completed_lesson_id:
                            return picked

        return self.lesson_for_slot(band, seq)

    def list_entries(
        self,
        *,
        include_legacy: bool = False,
        band: int | None = None,
        skill: str | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in self._by_id.values():
            if not include_legacy and entry.is_legacy:
                continue
            if band is not None and entry.target_grade != band:
                continue
            if skill is not None and entry.skill != skill:
                continue
            out.append(entry.summary())
        return out

    def band_skill_matrix(self, *, include_legacy: bool = False) -> dict[str, Any]:
        """Build a Band x Skill coverage grid for the /teacher console."""
        skills = list(CANONICAL_SKILLS.keys())
        rows: list[dict[str, Any]] = []
        for band in self.bands(include_legacy=include_legacy):
            cells: dict[str, list[dict[str, Any]]] = {s: [] for s in skills}
            for entry in self._by_band.get(band, []):
                if not include_legacy and entry.is_legacy:
                    continue
                cells.setdefault(entry.skill, []).append(
                    {
                        "lesson_id": entry.lesson_id,
                        "title": entry.title,
                        "rung_seq": entry.rung_seq,
                        "is_legacy": entry.is_legacy,
                        "word_count": entry.word_count,
                    }
                )
            rows.append(
                {
                    "band": band,
                    "rung_length": self.rung_length_for_band(band),
                    "skills": cells,
                }
            )
        return {
            "skills": [{"id": s, "name": CANONICAL_SKILLS[s]} for s in skills],
            "bands": rows,
            "rung_total": self.rung_count,
            "legacy_total": self.legacy_count,
            "total": self.total_count,
            "lessons_dir": str(self.lessons_dir),
            "warnings": self.load_warnings,
        }
