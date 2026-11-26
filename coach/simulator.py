#!/usr/bin/env python3
"""$0 multi-persona simulator for stress-testing the v2 Band Progression Engine.

Runs realistic student personas across a multi-rung ladder (Bands 5..12, 6 lessons/rung)
to verify:
- Smooth climbing for independent mastery (including 4u+1x Clear)
- Productive ZPD staying (guided wins never push a student down)
- Single bad-day resilience (even x=5, wc=0 requires 2-of-3 to step down)
- Q1 anchor tie-breaker behavior on 3/5 (u+g==3, x==2)
- 2-consecutive-downs teacher hold (prevents free-fall)
- 6-lesson rung exhaustion teacher hold (prevents silent infinite loops)
- Copy-paste Yellow Card habit flag without demoting/promoting
- Recognition-vs-writing teacher note (high x + high wc across 2 sessions)
- Max 1 band move per calendar day enforcement
- Zero whipsawing (no back-to-back UP->DOWN or DOWN->UP ping-pong)

Run:
    python3 -m coach.simulator
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable

from .progression import (
    CarryState,
    LessonOutcome,
    ProgressionResult,
    evaluate_progression,
)


@dataclass(frozen=True)
class SimulatedStep:
    step_num: int
    day: str
    band_before: int
    seq_before: int
    outcome: LessonOutcome
    result: ProgressionResult


@dataclass(frozen=True)
class PersonaSpec:
    name: str
    description: str
    start_band: int
    steps: int
    # Generator(step_idx_0based, current_band, seq) -> (u, g, x, wc, yc, anchor, stopped, same_day)
    generator: Callable[[int, int, int], tuple[int, int, int, int, int, str, bool, bool]]
    min_band: int = 5
    max_band: int = 12


@dataclass(frozen=True)
class PersonaReport:
    persona: PersonaSpec
    history: tuple[SimulatedStep, ...]
    final_band: int
    final_carry: CarryState
    up_moves: int
    down_moves: int
    holds: int
    all_flags: tuple[str, ...]
    whipsaws: int


def run_persona(spec: PersonaSpec, start_date: date = date(2026, 9, 1)) -> PersonaReport:
    band = spec.start_band
    carry = CarryState.initial()
    current_day = start_date
    history: list[SimulatedStep] = []
    up_moves = 0
    down_moves = 0
    holds = 0
    seen_flags: list[str] = []
    move_directions: list[tuple[int, str]] = []  # (step_num, 'UP'|'DOWN')

    for idx in range(spec.steps):
        u, g, x, wc, yc, anchor, stopped, same_day = spec.generator(idx, band, carry.seq)
        if idx > 0 and not same_day:
            current_day = current_day + timedelta(days=1)

        done = u + g + x
        outcome = LessonOutcome(
            lesson_id=f"sim_band_{band}_{carry.seq}",
            done=done,
            u=u,
            g=g,
            x=x,
            wc=wc,
            yc=yc,
            anchor=anchor,
            carry=carry.serialize(),
            stopped=stopped,
        )
        res = evaluate_progression(
            outcome,
            current_band=band,
            min_band=spec.min_band,
            max_band=spec.max_band,
            today=current_day,
        )
        history.append(
            SimulatedStep(
                step_num=idx + 1,
                day=current_day.isoformat(),
                band_before=band,
                seq_before=carry.seq,
                outcome=outcome,
                result=res,
            )
        )
        if res.band_delta > 0:
            up_moves += 1
            move_directions.append((idx + 1, "UP"))
        elif res.band_delta < 0:
            down_moves += 1
            move_directions.append((idx + 1, "DOWN"))
        if res.decision == "HOLD":
            holds += 1
        for flag in res.flags:
            if flag not in seen_flags:
                seen_flags.append(flag)

        band = res.next_band
        carry = res.next_carry

    # Whipsaw check: immediate reversal (UP then DOWN, or DOWN then UP) within 2 lessons
    whipsaws = 0
    for (s1, d1), (s2, d2) in zip(move_directions, move_directions[1:]):
        if d1 != d2 and (s2 - s1) <= 2:
            whipsaws += 1

    return PersonaReport(
        persona=spec,
        history=tuple(history),
        final_band=band,
        final_carry=carry,
        up_moves=up_moves,
        down_moves=down_moves,
        holds=holds,
        all_flags=tuple(seen_flags),
        whipsaws=whipsaws,
    )


def default_personas() -> list[PersonaSpec]:
    """8 realistic student personas covering normal ladders, edge cases, and stress tests."""

    def fast_climber(i: int, band: int, seq: int):
        # Mix of 5u, 4u+1g, and 4u+1x (all Clear); steps 2 & 3 on same day to test 1-move/day cap
        patterns = [
            (5, 0, 0, 0, 0, "u", False, False),
            (4, 0, 1, 1, 0, "u", False, False),  # UP on day 2
            (5, 0, 0, 0, 0, "u", False, True),   # same day
            (4, 1, 0, 0, 0, "u", False, True),   # 2nd Clear same day -> deferred by daily cap!
            (4, 0, 1, 0, 0, "x", False, False),  # next day -> UP executes!
            (5, 0, 0, 0, 0, "u", False, False),
            (4, 1, 0, 0, 0, "g", False, False),
            (5, 0, 0, 0, 0, "u", False, False),
        ]
        return patterns[i % len(patterns)]

    def zpd_steady_grower(i: int, band: int, seq: int):
        # Starts needing coaching (g=2..3), gradually achieves independent mastery (u=4..5)
        patterns = [
            (2, 3, 0, 0, 0, "g", False, False),  # m
            (2, 2, 1, 1, 0, "u", False, False),  # m
            (3, 1, 1, 1, 0, "u", False, False),  # m
            (4, 1, 0, 0, 0, "u", False, False),  # 1
            (3, 2, 0, 0, 0, "u", False, False),  # m
            (4, 0, 1, 1, 0, "u", False, False),  # 1 -> 2/3 Clears -> UP!
            (2, 2, 1, 1, 0, "g", False, False),  # m in new band
            (3, 2, 0, 0, 0, "u", False, False),  # m in new band
        ]
        return patterns[i % len(patterns)]

    def bad_day_recoverer(i: int, band: int, seq: int):
        # One catastrophic x=5, wc=0 bad day surrounded by solid work -> never demoted
        patterns = [
            (3, 2, 0, 0, 0, "u", False, False),  # m
            (0, 0, 5, 0, 0, "x", False, False),  # 0 (terrible day!)
            (3, 1, 1, 1, 0, "u", False, False),  # m (recovers)
            (4, 1, 0, 0, 0, "u", False, False),  # 1
            (4, 0, 1, 1, 0, "u", False, False),  # 1 -> UP!
        ]
        return patterns[i]

    def overplaced_struggler(i: int, band: int, seq: int):
        # Placed 2+ bands too high -> steps down, still frustrated -> 2nd down triggers HOLD
        return (1, 1, 3, 1, 0, "x", False, False)

    def anchor_tiebreaker_borderline(i: int, band: int, seq: int):
        # Always gets 3/5 (u=2, g=1, x=2):
        # first 2 lessons anchor is 'u'/'g' -> Stay ('m'); next 2 lessons anchor is 'x' -> Frustration ('0') -> DOWN
        if i < 2:
            return (2, 1, 2, 1, 0, "g", False, False)
        return (2, 1, 2, 1, 0, "x", False, False)

    def capable_copy_paster(i: int, band: int, seq: int):
        # Strong reader who keeps copy-pasting (yc=3..4): flagged, never promoted or demoted
        return (4, 1, 0, 0, 3, "u", False, False)

    def recognition_over_writing(i: int, band: int, seq: int):
        # Misses 3 open-response questions but catches all 3 on Turn-3 weigh-in (wc=3)
        return (1, 1, 3, 3, 0, "x", False, False)

    def rung_exhausted_plateau(i: int, band: int, seq: int):
        # 6 straight Instructional ('m') lessons -> cleanly triggers teacher check-in hold
        return (2, 2, 1, 1, 0, "u", False, False)

    def whipsaw_oscillator(i: int, band: int, seq: int):
        # Alternates 1, 0, m, 1, 0, m -> tests anti-whipsaw & rung cap
        cycle = [
            (4, 1, 0, 0, 0, "u", False, False),  # 1
            (1, 1, 3, 1, 0, "x", False, False),  # 0
            (2, 2, 1, 1, 0, "g", False, False),  # m
        ]
        return cycle[i % len(cycle)]

    return [
        PersonaSpec("Fast Climber", "Independent 4u-5u mastery + same-day cap check", 8, 8, fast_climber),
        PersonaSpec("ZPD Steady Grower", "Guided -> independent growth without penalty", 8, 8, zpd_steady_grower),
        PersonaSpec("Bad-Day Recoverer", "Single x=5, wc=0 day absorbed by 2-of-3 rule", 8, 5, bad_day_recoverer),
        PersonaSpec("Overplaced Struggler", "Steps down, then hits 2-consecutive-downs hold", 8, 6, overplaced_struggler),
        PersonaSpec("Anchor Tie-Breaker", "3/5 (x=2): an=g stays, an=x tips to Frustration", 8, 4, anchor_tiebreaker_borderline),
        PersonaSpec("Capable Copy-Paster", "High u with yc=3 -> stays + copy_paste_habit flag", 8, 4, capable_copy_paster),
        PersonaSpec("Recognition-vs-Writing", "High x=3 with wc=3 -> recognition gap note", 8, 3, recognition_over_writing),
        PersonaSpec("Rung-Exhausted Plateau", "6 straight 'm' lessons -> rung-exhausted hold", 8, 7, rung_exhausted_plateau),
        PersonaSpec("Whipsaw Oscillator", "Alternating 1/0/m -> zero whipsaws, clean hold at seq 6", 8, 6, whipsaw_oscillator),
    ]


def format_report(reports: list[PersonaReport]) -> str:
    lines: list[str] = []
    lines.append("=== v2 Band Progression Engine — $0 Multi-Persona Simulation ===\n")
    for rep in reports:
        p = rep.persona
        lines.append(f"[{p.name}] {p.description}")
        lines.append(
            f"  Start: Band {p.start_band}.1 -> End: Band {rep.final_band}.{rep.final_carry.seq} "
            f"| UP={rep.up_moves} DOWN={rep.down_moves} HOLD={rep.holds} Whipsaws={rep.whipsaws}"
        )
        if rep.all_flags:
            lines.append(f"  Flags: {', '.join(rep.all_flags)}")
        for s in rep.history:
            o = s.outcome
            r = s.result
            b = r.bucket or "-"
            flag_txt = f" [{', '.join(r.flags)}]" if r.flags else ""
            lines.append(
                f"    #{s.step_num} ({s.day}) B{s.band_before}.{s.seq_before} "
                f"u={o.u} g={o.g} x={o.x} wc={o.wc} yc={o.yc} an={o.anchor} "
                f"-> bucket={b} {r.decision:<4} -> B{r.next_band}.{r.next_seq} "
                f"(w='{r.next_carry.window or '-'}', d={r.next_carry.downs}, h='{r.next_carry.hold or '-'}'){flag_txt}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    reports = [run_persona(spec) for spec in default_personas()]
    print(format_report(reports))


if __name__ == "__main__":
    main()
