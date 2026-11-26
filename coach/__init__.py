"""Guided Reading Coach (v2) core package."""

from .engine import (
    LessonEngine,
    SessionState,
    TokenSigner,
    anchor_code,
    is_near_copy,
    is_passage_copy,
    is_refusal,
    items_code,
    parse_two_choice,
)
from .grader import GradeResult, SemanticGrader
from .progression import (
    DEFAULT_CARRY,
    CarryState,
    LessonOutcome,
    ProgressionResult,
    classify_lesson,
    evaluate_progression,
)
from .schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    LEGACY_TO_CANONICAL_SKILL,
    BandLengthSpec,
    ValidationReport,
    evaluate_passage_length,
    passage_word_count,
    validate_v5_lesson,
)

__all__ = [
    "BAND_WORD_TARGETS",
    "BandLengthSpec",
    "CANONICAL_SKILLS",
    "CarryState",
    "DEFAULT_CARRY",
    "GradeResult",
    "LEGACY_TO_CANONICAL_SKILL",
    "LessonEngine",
    "LessonOutcome",
    "ProgressionResult",
    "SemanticGrader",
    "SessionState",
    "TokenSigner",
    "ValidationReport",
    "anchor_code",
    "classify_lesson",
    "evaluate_passage_length",
    "evaluate_progression",
    "is_near_copy",
    "is_passage_copy",
    "is_refusal",
    "items_code",
    "parse_two_choice",
    "passage_word_count",
    "validate_v5_lesson",
]
