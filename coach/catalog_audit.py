#!/usr/bin/env python3
"""$0 pre-flight catalog audit for legacy v3 lesson sources (`*.source.json`).

Checks every lesson against our locked 6-skill taxonomy and v5 quality gates:
- Canonical 6-skill mapping (`process` -> `text_structure`,
  `literary_text` & `authors_craft` -> `craft_and_perspective`)
- Word counts & passage-part counts by reading band
- Character-split `not_required` corruption
- Near-duplicate passage parts (vocabulary overlap >= 70%)
- Legacy `cloze` items (must be rewritten to active concept-application items)
- Non-5 item counts or missing core fields

Run:
    python3 -m coach.catalog_audit /path/to/readJson/lessons/src
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path
from typing import Any

from .schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    LEGACY_TO_CANONICAL_SKILL,
    evaluate_passage_length,
)


def audit_directory(src_dir: Path) -> dict[str, Any]:
    files = sorted(src_dir.glob("*.source.json"))
    by_band: dict[int, list[int]] = collections.defaultdict(list)
    by_canonical: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    issues: dict[str, Any] = {
        "char_split": [],
        "dup_parts": [],
        "cloze_items": 0,
        "cloze_files": [],
        "non5_items": [],
        "unknown_skill": [],
    }

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        band = int(meta.get("irl_grade", 0))
        legacy_skill = str(meta.get("skill", ""))
        canonical = LEGACY_TO_CANONICAL_SKILL.get(legacy_skill)
        if canonical is None:
            issues["unknown_skill"].append((path.name, legacy_skill))
        else:
            by_canonical[canonical].append((band, path.name))

        parts = list(data.get("passage", {}).values())
        words = len(re.findall(r"[A-Za-z0-9'-]+", " ".join(parts)))
        by_band[band].append(words)

        # Duplicate passage parts check
        dup_found = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                si = set(re.findall(r"[a-z]+", parts[i].lower()))
                sj = set(re.findall(r"[a-z]+", parts[j].lower()))
                if si and sj and len(si & sj) / min(len(si), len(sj)) >= 0.70:
                    dup_found = True
                    break
            if dup_found:
                break
        if dup_found:
            issues["dup_parts"].append(path.name)

        items = data.get("items", [])
        if len(items) != 5:
            issues["non5_items"].append((path.name, len(items)))

        has_cloze = False
        has_split = False
        for item in items:
            if item.get("type") == "cloze":
                issues["cloze_items"] += 1
                has_cloze = True
            nr = item.get("tutor_only", {}).get("not_required", [])
            if any(isinstance(val, str) and len(val) <= 2 for val in nr):
                has_split = True
        if has_cloze:
            issues["cloze_files"].append(path.name)
        if has_split:
            issues["char_split"].append(path.name)

    return {
        "total_files": len(files),
        "by_band": dict(by_band),
        "by_canonical": dict(by_canonical),
        "issues": issues,
    }


def format_audit(report: dict[str, Any]) -> str:
    lines = [f"=== Legacy v3 Catalog Pre-Flight Audit ({report['total_files']} source files) ===", ""]
    lines.append("Mapped to 6 Canonical Skills:")
    for skill, label in CANONICAL_SKILLS.items():
        rows = report["by_canonical"].get(skill, [])
        bands = sorted({b for b, _ in rows})
        lines.append(f"  {skill:<22} ({len(rows):>3} lessons) | bands={bands} | {label}")

    lines.append("\nPassage Word Counts by Reading Band (vs. Structural Targets):")
    for band in sorted(report["by_band"]):
        ws = report["by_band"][band]
        spec = BAND_WORD_TARGETS.get(band)
        in_range = sum(1 for w in ws if evaluate_passage_length(w, band)[0] == "in_range")
        target_txt = f"target {spec.min_words}-{spec.max_words}w ({in_range}/{len(ws)} in range)" if spec else "no target"
        lines.append(
            f"  Band {band:>2}: n={len(ws):>3} | min={min(ws):>3}  median={int(statistics.median(ws)):>3}  max={max(ws):>3}w | {target_txt}"
        )

    iss = report["issues"]
    lines.append("\nPre-Flight Quality Flags:")
    lines.append(f"  char_split not_required : {len(iss['char_split'])} files")
    if iss["char_split"]:
        lines.append(f"    samples: {iss['char_split'][:8]}")
    lines.append(f"  duplicate passage parts : {len(iss['dup_parts'])} files")
    if iss["dup_parts"]:
        lines.append(f"    samples: {iss['dup_parts'][:8]}")
    lines.append(f"  legacy cloze items      : {iss['cloze_items']} items across {len(iss['cloze_files'])} files")
    lines.append(f"  non-5 item lessons      : {len(iss['non5_items'])} files {iss['non5_items'][:5]}")
    lines.append(f"  unknown skills          : {len(iss['unknown_skill'])}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit legacy v3 source lessons before v5 conversion")
    ap.add_argument("src_dir", help="Path to readJson/lessons/src directory")
    args = ap.parse_args()
    src = Path(args.src_dir)
    if not src.is_dir():
        raise SystemExit(f"Source directory not found or not accessible: {src}")
    report = audit_directory(src)
    print(format_audit(report))


if __name__ == "__main__":
    main()
