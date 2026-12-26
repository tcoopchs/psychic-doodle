"""Stateless v2 Band Progression Engine for Guided Reading Coach.

Evaluates completed lesson outcomes (or verified v5 signed tickets) against a
stateless `carry` string to decide the student's next band, sequence, and any
orthogonal teacher flags — with zero database and zero PII.

Locked v2 Pedagogy Rules (5-item lesson, u + g + x == 5):
- Buckets:
    * '1' (Clear, counts toward UP):
        u >= 4  (covers 5u, 4u+1g, and 4u+1x; guided wins never earn UP alone)
    * '0' (Frustration, counts toward DOWN):
        x >= 3, OR (u + g == 3 and anchor == 'x')  (Q1 anchor is the 3/5 tie-breaker)
    * 'm' (Instructional, STAY):
        everything else (productive struggle / ZPD sweet spot)
- Copy-paste override:
    * yc >= 3 in a single lesson forces bucket 'm' (never promotes, never demotes a
      capable reader) and raises `copy_paste_habit`.
    * yc >= 2 across 2 consecutive lessons also raises `copy_paste_habit`.
- Window (3-lesson rolling carry window):
    * 2 of last 3 Clears ('1')       -> UP (next band, seq 1, window cleared, downs reset)
    * 2 of last 3 Frustrations ('0') -> DOWN (prev band, seq 1, window cleared, downs += 1)
    * Otherwise                      -> STAY (advance seq 1..6)
    * Even an extreme single lesson (x=5, wc=0) still requires 2-of-3 in case of a bad day.
- Safeguards & Orthogonal Teacher Flags:
    * Max 1 band move per calendar day (`today` ISO date) -> defers move with `daily_move_cap_deferred`.
    * 2 consecutive down-moves -> moves to lower band and places `hold="2d"` + `teacher_hold_two_downs`.
    * Completing lesson 6 of a 6-lesson rung without moving (including 6 straight 'm') ->
      places `hold="rx"` + `teacher_hold_rung_exhausted`.
    * High misses + high weigh-in catches (`x >= 2 and wc >= 2`) across 2 consecutive
      lessons -> `recognition_vs_writing_gap` teacher note.
    * Stopped / incomplete lessons (`stop=1` or `done < expected_items`) do not mutate
      the 3-lesson window or change bands (`stopped_incomplete`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


VALID_ANCHORS = ("u", "g", "x", "-")
VALID_BUCKETS = ("1", "m", "0")
VALID_HOLDS = ("", "2d", "rx")
SKILL_VECTOR_ORDER = (
    "vocab",
    "main_idea",
    "inference",
    "text_structure",
    "argument_evidence",
    "craft_and_perspective",
)
VALID_SKILL_STATES = ("-", "1", "m", "0")
EMPTY_SKILL_VECTOR = "-" * len(SKILL_VECTOR_ORDER)
RUNG_LENGTH = 6
MAX_RUNG_LENGTH = 12
WINDOW_SIZE = 3


def update_skill_vector(skills: str, skill: str | None, bucket: str | None) -> str:
    """Return a new 6-char skill health vector with `skill` updated to `bucket`."""
    base = skills if (len(skills) == len(SKILL_VECTOR_ORDER) and all(c in VALID_SKILL_STATES for c in skills)) else EMPTY_SKILL_VECTOR
    if not skill or not bucket or skill not in SKILL_VECTOR_ORDER or bucket not in VALID_BUCKETS:
        return base
    idx = SKILL_VECTOR_ORDER.index(skill)
    chars = list(base)
    chars[idx] = bucket
    return "".join(chars)


def skill_vector_to_dict(skills: str) -> dict[str, str]:
    base = skills if len(skills) == len(SKILL_VECTOR_ORDER) else EMPTY_SKILL_VECTOR
    return {sk: base[i] for i, sk in enumerate(SKILL_VECTOR_ORDER)}


def _normalize_day(today: date | str | None) -> str:
    """Convert date or YYYY-MM-DD / YYYYMMDD string to compact YYYYMMDD (or '')."""
    if today is None:
        return ""
    if isinstance(today, date):
        return today.strftime("%Y%m%d")
    raw = str(today).strip().replace("-", "")
    if not raw or raw == "-":
        return ""
    if len(raw) != 8 or not raw.isdigit():
        raise ValueError(f"Invalid date format for today: {today!r} (expected YYYY-MM-DD or YYYYMMDD)")
    return raw


@dataclass(frozen=True)
class CarryState:
    """Stateless progression carry state embedded in signed tokens & tickets.

    Serialized format (ticket-safe, no '|' or '='):
        s<seq>,w<window|->,d<downs>,m<m_streak>,wc<wc_streak>,yc<yc_streak>,ld<YYYYMMDD|->,h<hold|->
    Example initial carry:
        s1,w-,d0,m0,wc0,yc0,ld-,h-
    """

    seq: int = 1
    window: str = ""
    downs: int = 0
    m_streak: int = 0
    wc_streak: int = 0
    yc_streak: int = 0
    last_move_day: str = ""
    hold: str = ""
    skills: str = EMPTY_SKILL_VECTOR
    max_seq: int = field(default=RUNG_LENGTH, repr=False, compare=False)

    def __post_init__(self) -> None:
        limit = max(1, min(MAX_RUNG_LENGTH, int(self.max_seq)))
        if not (1 <= self.seq <= limit):
            raise ValueError(f"seq must be 1..{limit}, got {self.seq}")
        if len(self.window) > WINDOW_SIZE or any(ch not in VALID_BUCKETS for ch in self.window):
            raise ValueError(f"Invalid window: {self.window!r}")
        if self.downs < 0 or self.m_streak < 0 or self.wc_streak < 0 or self.yc_streak < 0:
            raise ValueError("Streak/down counters cannot be negative.")
        if self.last_move_day and (len(self.last_move_day) != 8 or not self.last_move_day.isdigit()):
            raise ValueError(f"Invalid last_move_day: {self.last_move_day!r}")
        if self.hold not in VALID_HOLDS:
            raise ValueError(f"Invalid hold code: {self.hold!r}")
        if len(self.skills) != len(SKILL_VECTOR_ORDER) or any(ch not in VALID_SKILL_STATES for ch in self.skills):
            raise ValueError(f"Invalid skill vector: {self.skills!r}")

    @classmethod
    def initial(cls, *, max_seq: int = RUNG_LENGTH) -> "CarryState":
        return cls(max_seq=max_seq)

    def serialize(self) -> str:
        w = self.window if self.window else "-"
        ld = self.last_move_day if self.last_move_day else "-"
        h = self.hold if self.hold else "-"
        base = (
            f"s{self.seq},w{w},d{self.downs},m{self.m_streak},"
            f"wc{self.wc_streak},yc{self.yc_streak},ld{ld},h{h}"
        )
        if self.skills != EMPTY_SKILL_VECTOR:
            return f"{base},sk{self.skills}"
        return base

    @classmethod
    def parse(cls, raw: str | None, *, max_seq: int = RUNG_LENGTH) -> "CarryState":
        if not raw or raw.strip() in ("", "1.0..0"):
            return cls.initial(max_seq=max_seq)
        parts = raw.strip().split(",")
        if len(parts) not in (8, 9):
            raise ValueError(f"Malformed carry string: {raw!r}")
        prefixes = ("s", "w", "d", "m", "wc", "yc", "ld", "h")
        vals: dict[str, str] = {}
        for part, pref in zip(parts[:8], prefixes):
            if not part.startswith(pref):
                raise ValueError(f"Expected prefix {pref!r} in carry part {part!r}")
            vals[pref] = part[len(pref):]
        skills_val = EMPTY_SKILL_VECTOR
        if len(parts) == 9:
            if not parts[8].startswith("sk"):
                raise ValueError(f"Expected prefix 'sk' in carry part {parts[8]!r}")
            skills_val = parts[8][2:]
        seq_val = int(vals["s"])
        eff_max = max(max_seq, MAX_RUNG_LENGTH if seq_val > RUNG_LENGTH else RUNG_LENGTH)
        return cls(
            seq=seq_val,
            window="" if vals["w"] == "-" else vals["w"],
            downs=int(vals["d"]),
            m_streak=int(vals["m"]),
            wc_streak=int(vals["wc"]),
            yc_streak=int(vals["yc"]),
            last_move_day="" if vals["ld"] == "-" else vals["ld"],
            hold="" if vals["h"] == "-" else vals["h"],
            skills=skills_val,
            max_seq=eff_max,
        )

    def clear_hold(self, reset_seq: bool = True) -> "CarryState":
        """Return a new CarryState after a teacher reviews and clears a hold."""
        return CarryState(
            seq=1 if reset_seq else self.seq,
            window="",
            downs=0,
            m_streak=0,
            wc_streak=self.wc_streak,
            yc_streak=self.yc_streak,
            last_move_day=self.last_move_day,
            hold="",
            skills=EMPTY_SKILL_VECTOR if reset_seq else self.skills,
            max_seq=self.max_seq,
        )


DEFAULT_CARRY = CarryState.initial().serialize()


@dataclass(frozen=True)
class LessonOutcome:
    """Unambiguous outcome of one lesson, directly constructible from a verified v5 ticket."""

    lesson_id: str
    done: int
    u: int
    g: int
    x: int
    wc: int
    yc: int
    anchor: str  # "u" | "g" | "x" | "-"
    carry: str = DEFAULT_CARRY
    stopped: bool = False
    expected_items: int = 5

    def __post_init__(self) -> None:
        if self.u + self.g + self.x != self.done:
            raise ValueError(f"Accounting mismatch: u({self.u}) + g({self.g}) + x({self.x}) != done({self.done})")
        if self.wc < 0 or self.wc > self.x:
            raise ValueError(f"weigh_in_caught ({self.wc}) must be between 0 and x ({self.x})")
        if self.yc < 0:
            raise ValueError(f"yellow_cards ({self.yc}) cannot be negative")
        if self.anchor not in VALID_ANCHORS:
            raise ValueError(f"anchor must be one of {VALID_ANCHORS}, got {self.anchor!r}")
        if self.done == 0 and self.anchor != "-":
            raise ValueError("anchor must be '-' when done == 0")
        if self.done > 0 and self.anchor == "-":
            raise ValueError("anchor cannot be '-' when done > 0")
        if self.anchor == "u" and self.u == 0:
            raise ValueError("anchor is 'u' but u == 0")
        if self.anchor == "g" and self.g == 0:
            raise ValueError("anchor is 'g' but g == 0")
        if self.anchor == "x" and self.x == 0:
            raise ValueError("anchor is 'x' but x == 0")

    @classmethod
    def from_ticket_fields(cls, fields: dict[str, Any], expected_items: int = 5) -> "LessonOutcome":
        """Build a LessonOutcome from fields returned by TokenSigner.verify_ticket()."""
        version = fields.get("version")
        if version and version != "v5":
            raise ValueError(f"Unsupported ticket version {version!r}; v5 required for unambiguous anchor tracking.")
        anchor = str(fields["an"])
        if anchor not in VALID_ANCHORS:
            raise ValueError(f"Ticket anchor field must be one of {VALID_ANCHORS}, got {anchor!r}")
        done = int(fields["done"])
        u = int(fields["u"])
        g = int(fields["g"])
        x = int(fields["x"])
        raw_items = fields.get("items")
        if raw_items is not None:
            if done == 0:
                if raw_items != "-":
                    raise ValueError(f"Expected items='-' when done=0, got {raw_items!r}")
            else:
                if len(raw_items) != done or any(ch not in ("u", "g", "x") for ch in raw_items):
                    raise ValueError(f"Invalid items sequence {raw_items!r} for done={done}")
                if raw_items[0] != anchor:
                    raise ValueError(f"Anchor mismatch: an={anchor!r} vs items[0]={raw_items[0]!r}")
                if raw_items.count("u") != u or raw_items.count("g") != g or raw_items.count("x") != x:
                    raise ValueError(f"Counts (u={u}, g={g}, x={x}) do not match items={raw_items!r}")
        return cls(
            lesson_id=str(fields["from"]),
            done=done,
            u=u,
            g=g,
            x=x,
            wc=int(fields["wc"]),
            yc=int(fields["yc"]),
            anchor=anchor,
            carry=str(fields.get("carry", DEFAULT_CARRY)),
            stopped=str(fields.get("stop", "0")) == "1",
            expected_items=expected_items,
        )


@dataclass(frozen=True)
class ProgressionResult:
    """Deterministic progression decision, updated carry state, and orthogonal teacher flags."""

    bucket: str | None  # "1" | "m" | "0" | None (stopped/incomplete)
    decision: str       # "UP" | "DOWN" | "STAY" | "HOLD"
    prev_band: int
    next_band: int
    next_seq: int
    next_carry: CarryState
    flags: tuple[str, ...]
    rationale: str
    recommended_skill: str | None = None

    @property
    def band_delta(self) -> int:
        return self.next_band - self.prev_band

    @property
    def held(self) -> bool:
        return bool(self.next_carry.hold)

    @property
    def next_carry_str(self) -> str:
        return self.next_carry.serialize()


def classify_lesson(outcome: LessonOutcome) -> tuple[str | None, list[str], str]:
    """Classify a single lesson into bucket '1' (Clear), 'm' (Instructional), '0' (Frustration), or None.

    Returns (bucket, bucket_flags, reason).
    """
    if outcome.stopped or outcome.done < outcome.expected_items:
        return (
            None,
            ["stopped_incomplete"],
            f"Lesson stopped/incomplete ({outcome.done}/{outcome.expected_items}); window unchanged.",
        )

    if outcome.yc >= 3:
        return (
            "m",
            ["copy_paste_habit"],
            f"High copy-paste count (yc={outcome.yc}); held at Instructional ('m') with teacher flag.",
        )

    # Clear ('1'): independent mastery on >= 4 of 5 items (5u, 4u+1g, or 4u+1x)
    if outcome.u >= 4:
        return (
            "1",
            [],
            f"Clear ('1'): {outcome.u}/{outcome.done} unaided mastery (g={outcome.g}, x={outcome.x}).",
        )

    # Frustration ('0'): x >= 3, OR 3/5 borderline (u+g == 3, x == 2) broken by anchor miss
    if outcome.x >= 3:
        return (
            "0",
            [],
            f"Frustration ('0'): {outcome.x}/{outcome.done} misses (u={outcome.u}, g={outcome.g}).",
        )

    if (outcome.u + outcome.g) == 3 and outcome.anchor == "x":
        return (
            "0",
            [],
            f"Frustration ('0'): borderline 3/5 (u={outcome.u}, g={outcome.g}, x={outcome.x}) with Q1 anchor miss tie-breaker.",
        )

    # Instructional ('m'): productive struggle / ZPD sweet spot
    return (
        "m",
        [],
        f"Instructional ('m'): ZPD sweet spot (u={outcome.u}, g={outcome.g}, x={outcome.x}, an={outcome.anchor}).",
    )


def evaluate_progression(
    outcome: LessonOutcome,
    *,
    current_band: int,
    min_band: int = 4,
    max_band: int = 12,
    rung_length: int = RUNG_LENGTH,
    today: date | str | None = None,
    carry_override: CarryState | None = None,
    skill: str | None = None,
) -> ProgressionResult:
    """Evaluate a completed lesson outcome and return the next band, sequence, carry, and teacher flags."""
    if not (min_band <= current_band <= max_band):
        raise ValueError(f"current_band ({current_band}) must be within [{min_band}, {max_band}]")
    eff_rung = max(1, min(MAX_RUNG_LENGTH, int(rung_length)))

    carry = carry_override if carry_override is not None else CarryState.parse(outcome.carry, max_seq=eff_rung)
    today_str = _normalize_day(today)
    flags: list[str] = []

    # If already on an active teacher hold, do not auto-advance until teacher clears hold
    if carry.hold:
        hold_flag = "teacher_hold_two_downs" if carry.hold == "2d" else "teacher_hold_rung_exhausted"
        return ProgressionResult(
            bucket=None,
            decision="HOLD",
            prev_band=current_band,
            next_band=current_band,
            next_seq=carry.seq,
            next_carry=carry,
            flags=(hold_flag,),
            rationale=f"Active teacher hold ({carry.hold}); awaiting teacher check-in before resuming moves.",
        )

    bucket, bucket_flags, bucket_reason = classify_lesson(outcome)
    flags.extend(bucket_flags)

    # Update orthogonal diagnostic streaks (never alter bucket/band logic)
    # 1. Copy-paste streak (yc >= 2 across consecutive sessions)
    if outcome.yc >= 2:
        next_yc_streak = carry.yc_streak + 1
    else:
        next_yc_streak = 0
    if next_yc_streak >= 2 and "copy_paste_habit" not in flags:
        flags.append("copy_paste_habit")

    # 2. Recognition-vs-writing streak (high x + high wc across 2 consecutive sessions)
    if outcome.x >= 2 and outcome.wc >= 2:
        next_wc_streak = carry.wc_streak + 1
    else:
        next_wc_streak = 0
    if next_wc_streak >= 2:
        flags.append("recognition_vs_writing_gap")

    # Stopped / incomplete lesson: keep band, seq, window, downs, m_streak, and skills intact
    if bucket is None:
        next_carry = CarryState(
            seq=carry.seq,
            window=carry.window,
            downs=carry.downs,
            m_streak=carry.m_streak,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=carry.last_move_day,
            hold="",
            skills=carry.skills,
            max_seq=eff_rung,
        )
        return ProgressionResult(
            bucket=None,
            decision="STAY",
            prev_band=current_band,
            next_band=current_band,
            next_seq=next_carry.seq,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=bucket_reason,
        )

    # Update per-band 6-skill health vector when skill is provided
    valid_skill = skill if skill in SKILL_VECTOR_ORDER else None
    prev_skill_status = carry.skills[SKILL_VECTOR_ORDER.index(valid_skill)] if valid_skill else "-"
    next_skills = update_skill_vector(carry.skills, valid_skill, bucket)

    # Update rolling 3-lesson window
    next_window = (carry.window + bucket)[-WINDOW_SIZE:]
    clears = next_window.count("1")
    frustrations = next_window.count("0")
    next_m_streak = (carry.m_streak + 1) if bucket == "m" else 0

    proposed = "STAY"
    if clears >= 2:
        proposed = "UP"
    elif frustrations >= 2:
        proposed = "DOWN"

    # Skill-aware guard 1: require clearing >= 2 distinct skills before promoting UP
    # (applies when skill tracking is active and the student has only cleared 1 distinct skill)
    if proposed == "UP" and valid_skill and next_skills.count("1") < 2:
        flags.append("needs_second_skill_clear")
        proposed = "STAY"

    # Skill-aware guard 2: isolated skill bottleneck protection
    # If struggle is isolated to 1-2 skills while the student has already cleared another skill
    # at this band (and hasn't already frustrated on this exact skill once before), target extra
    # practice on that weak skill at the same band rather than dropping text complexity prematurely.
    if (
        proposed == "DOWN"
        and valid_skill
        and bucket == "0"
        and prev_skill_status != "0"
        and next_skills.count("1") >= 1
        and next_skills.count("0") <= 2
        and carry.seq < eff_rung
    ):
        flags.append(f"skill_bottleneck:{valid_skill}")
        next_seq = carry.seq + 1
        next_carry = CarryState(
            seq=next_seq,
            window="0",
            downs=carry.downs,
            m_streak=next_m_streak,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=carry.last_move_day,
            hold="",
            skills=next_skills,
            max_seq=eff_rung,
        )
        return ProgressionResult(
            bucket=bucket,
            decision="STAY",
            prev_band=current_band,
            next_band=current_band,
            next_seq=next_seq,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=(
                f"{bucket_reason} Struggle appears isolated to '{valid_skill}' while clearing other Band {current_band} skills "
                f"-> STAY at Band {current_band} with targeted '{valid_skill}' practice instead of dropping band."
            ),
            recommended_skill=valid_skill,
        )

    # Max 1 band move per calendar day
    if proposed in ("UP", "DOWN") and today_str and carry.last_move_day == today_str:
        flags.append("daily_move_cap_deferred")
        next_seq = carry.seq + 1 if carry.seq < eff_rung else eff_rung
        next_carry = CarryState(
            seq=next_seq,
            window=next_window,
            downs=carry.downs,
            m_streak=next_m_streak,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=carry.last_move_day,
            hold="",
            skills=next_skills,
            max_seq=eff_rung,
        )
        return ProgressionResult(
            bucket=bucket,
            decision="STAY",
            prev_band=current_band,
            next_band=current_band,
            next_seq=next_carry.seq,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=f"{bucket_reason} Window '{next_window}' earned {proposed}, deferred by max 1 move/day rule.",
        )

    # Handle UP move
    if proposed == "UP":
        if current_band >= max_band:
            flags.append("at_top_band")
            next_seq = (carry.seq % eff_rung) + 1
            next_carry = CarryState(
                seq=next_seq,
                window="",
                downs=0,
                m_streak=0,
                wc_streak=next_wc_streak,
                yc_streak=next_yc_streak,
                last_move_day=today_str or carry.last_move_day,
                hold="",
                skills=next_skills,
                max_seq=eff_rung,
            )
            return ProgressionResult(
                bucket=bucket,
                decision="STAY",
                prev_band=current_band,
                next_band=max_band,
                next_seq=next_carry.seq,
                next_carry=next_carry,
                flags=tuple(flags),
                rationale=f"{bucket_reason} Window '{next_window}' met UP criteria at top band ({max_band}).",
            )

        next_band = current_band + 1
        next_carry = CarryState(
            seq=1,
            window="",
            downs=0,
            m_streak=0,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=today_str or carry.last_move_day,
            hold="",
            skills=EMPTY_SKILL_VECTOR,
            max_seq=eff_rung,
        )
        return ProgressionResult(
            bucket=bucket,
            decision="UP",
            prev_band=current_band,
            next_band=next_band,
            next_seq=1,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=f"{bucket_reason} Window '{next_window}' ({clears}/3 Clears) -> UP to Band {next_band}.1.",
        )

    # Handle DOWN move
    if proposed == "DOWN":
        next_downs = carry.downs + 1
        at_bottom = current_band <= min_band
        if at_bottom:
            flags.append("at_bottom_band")
            next_band = min_band
        else:
            next_band = current_band - 1

        # 2 consecutive down-moves -> place teacher hold at the lower band
        if next_downs >= 2:
            flags.append("teacher_hold_two_downs")
            next_carry = CarryState(
                seq=1,
                window="",
                downs=next_downs,
                m_streak=0,
                wc_streak=next_wc_streak,
                yc_streak=next_yc_streak,
                last_move_day=today_str or carry.last_move_day,
                hold="2d",
                skills=EMPTY_SKILL_VECTOR,
                max_seq=eff_rung,
            )
            return ProgressionResult(
                bucket=bucket,
                decision="HOLD",
                prev_band=current_band,
                next_band=next_band,
                next_seq=1,
                next_carry=next_carry,
                flags=tuple(flags),
                rationale=(
                    f"{bucket_reason} Window '{next_window}' triggered 2nd consecutive down-move -> "
                    f"Band {next_band}.1 + teacher hold."
                ),
            )

        next_carry = CarryState(
            seq=1,
            window="",
            downs=next_downs,
            m_streak=0,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=today_str or carry.last_move_day,
            hold="",
            skills=EMPTY_SKILL_VECTOR,
            max_seq=eff_rung,
        )
        decision = "STAY" if at_bottom else "DOWN"
        return ProgressionResult(
            bucket=bucket,
            decision=decision,
            prev_band=current_band,
            next_band=next_band,
            next_seq=1,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=(
                f"{bucket_reason} Window '{next_window}' ({frustrations}/3 Frustrations) -> "
                + (f"at bottom band ({min_band})." if at_bottom else f"DOWN to Band {next_band}.1.")
            ),
        )

    # Handle STAY (dynamic rung exhaustion: 6 in Wave 1 -> 12 in Wave 2)
    if carry.seq >= eff_rung or next_m_streak >= eff_rung:
        flags.append("teacher_hold_rung_exhausted")
        next_carry = CarryState(
            seq=eff_rung,
            window=next_window,
            downs=carry.downs,
            m_streak=next_m_streak,
            wc_streak=next_wc_streak,
            yc_streak=next_yc_streak,
            last_move_day=carry.last_move_day,
            hold="rx",
            skills=next_skills,
            max_seq=eff_rung,
        )
        return ProgressionResult(
            bucket=bucket,
            decision="HOLD",
            prev_band=current_band,
            next_band=current_band,
            next_seq=eff_rung,
            next_carry=next_carry,
            flags=tuple(flags),
            rationale=(
                f"{bucket_reason} Exhausted {eff_rung}-lesson rung in Band {current_band} "
                f"(m_streak={next_m_streak}) -> teacher check-in hold."
            ),
        )

    # Non-blocking teacher check-in flag after Rung 1 (Lesson 6) when Wave 2 (12 lessons/band) is active
    if eff_rung > RUNG_LENGTH and carry.seq == RUNG_LENGTH:
        flags.append("rung_1_complete")

    next_seq = carry.seq + 1
    next_carry = CarryState(
        seq=next_seq,
        window=next_window,
        downs=carry.downs,
        m_streak=next_m_streak,
        wc_streak=next_wc_streak,
        yc_streak=next_yc_streak,
        last_move_day=carry.last_move_day,
        hold="",
        skills=next_skills,
        max_seq=eff_rung,
    )
    stay_note = (
        f" Cleared only 1 distinct skill so far — need a 2nd distinct skill clear before moving up."
        if "needs_second_skill_clear" in flags
        else ""
    )
    return ProgressionResult(
        bucket=bucket,
        decision="STAY",
        prev_band=current_band,
        next_band=current_band,
        next_seq=next_seq,
        next_carry=next_carry,
        flags=tuple(flags),
        rationale=f"{bucket_reason} Window '{next_window}' -> STAY in Band {current_band}.{next_seq}.{stay_note}",
    )
