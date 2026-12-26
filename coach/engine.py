"""Deterministic 3-turn guided reading state machine + stateless HMAC tokens.

Architecture (v2 — Teaching Tool, Not a Worksheet):
- Deterministic Python enforces structure, pacing, and honest accounting:
  * Upfront skill framing + optional "How this skill works" guide
  * Verbatim passage display + subtle per-question "Watch for..." coaching cue
  * Hard 3-turn ceiling per question (students never get trapped or agitated):
      Turn 1 (ATTEMPT_1): open try -> unaided win OR tailored Coaching Nudge 1
      Turn 2 (ATTEMPT_2): retry after nudge -> guided win OR recorded MISS + explain why
      Turn 3 (TWO_CHOICE): weigh Choice A vs Choice B ($0 deterministic) -> explain & move on
  * Guaranteed accounting: u + g + x == done (u=unaided, g=guided, x=miss, wc=weigh-in caught)
  * Stateless HMAC-SHA256 signed session & completion tokens (no DB, no PII)

- Bounded LLM Coach (`SemanticGrader.grade_and_coach`) handles adaptive teaching:
  * Recognizes 4 distinct verdicts: correct, true_off_target ("both right and wrong"),
    partial, and miss
  * Tailors Coaching Nudge 1 to what the student actually wrote while pointing back
    to `target_clue` in the passage (never revealing the answer prematurely)
  * On a 2nd miss, calmly explains WHY the student's answer missed before the 2-choice weigh-in
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .grader import ChallengeResult, GradeResult, SemanticGrader
from .progression import DEFAULT_CARRY
from .schema import resolve_skill_guide
from .workbench import (
    locate_clue_targets,
    locate_vocab_target,
    scaffolding_tier_for_grade,
    segment_passage_parts,
    strip_internal_fields,
)


ANCHOR_CODES = {"unaided": "u", "guided": "g", "miss": "x"}


def letter_grade_for_percent(percent: int) -> str:
    """Convert a 0-100 integer percentage into a standard school letter grade."""
    p = max(0, min(100, int(percent)))
    for cutoff, letter in (
        (93, "A"),
        (90, "A-"),
        (87, "B+"),
        (83, "B"),
        (80, "B-"),
        (77, "C+"),
        (73, "C"),
        (70, "C-"),
        (67, "D+"),
        (63, "D"),
        (60, "D-"),
    ):
        if p >= cutoff:
            return letter
    return "F"


_LOW_EFFORT_VERDICTS = {"refusal", "copy_paste", "off_task"}


def compute_lesson_grade(
    item_diagnostics: list[dict[str, Any]],
    *,
    total_items: int,
    yellow_cards: int = 0,
) -> dict[str, Any]:
    """Compute a deterministic ($0) 100-point Mastery & Effort Grade for teacher check-in.

    Per-item scoring (for standard 5-item lessons, 20 pts each):
      - Unaided (Try 1):                                   20 / 20 (100%)
      - Guided (Try 2) after genuine Try-1 attempt:        16 / 20 (80%)
      - Guided (Try 2) after Try-1 skip/copy-paste:        12 / 20 (60%)
      - Miss caught on Turn-3 A/B weigh-in:                10 / 20 (50%)
      - Miss missed on Turn-3 A/B (genuine effort):         5 / 20 (25%)
      - Miss missed on Turn-3 A/B (low effort both tries):  0 / 20 (0%)
    """
    n = max(1, int(total_items))
    per_item_max = 100 // n if 100 % n == 0 else 20
    max_points = per_item_max * n

    breakdown: list[dict[str, Any]] = []
    earned = 0
    try1_skips = 0
    low_effort_items = 0

    for idx in range(n):
        if idx < len(item_diagnostics):
            d = item_diagnostics[idx]
            outcome = str(d.get("outcome", "miss"))
            a1 = str(d.get("a1", ""))
            a2 = str(d.get("a2", ""))
            wc = bool(d.get("wc", False))
            a1_low = a1 in _LOW_EFFORT_VERDICTS
            a2_low = a2 in _LOW_EFFORT_VERDICTS
            if a1 in ("refusal", "off_task"):
                try1_skips += 1
            if a1_low:
                low_effort_items += 1

            if outcome == "unaided":
                pts = per_item_max
                tag, status = "Try 1 ✓", "unaided"
            elif outcome == "guided":
                if a1_low:
                    pts = round(per_item_max * 0.60)
                    tag = "Copy → Coached" if a1 == "copy_paste" else "Skip → Coached"
                    status = "guided_low"
                else:
                    pts = round(per_item_max * 0.80)
                    tag, status = "Coached", "guided"
            else:
                if wc:
                    pts = round(per_item_max * 0.50)
                    tag, status = "Miss (A/B ✓)", "miss_caught"
                elif a1_low and a2_low:
                    pts = 0
                    tag, status = "No Effort", "miss_zero"
                else:
                    pts = round(per_item_max * 0.25)
                    tag, status = "Missed", "miss"
        else:
            pts = 0
            tag, status = "Incomplete", "incomplete"

        earned += pts
        breakdown.append({
            "item": idx + 1,
            "points": pts,
            "max_points": per_item_max,
            "tag": tag,
            "status": status,
        })

    percent = round((earned / max_points) * 100) if max_points > 0 else 0
    return {
        "points": earned,
        "max_points": max_points,
        "percent": percent,
        "letter": letter_grade_for_percent(percent),
        "try1_skips": try1_skips,
        "low_effort_items": low_effort_items,
        "yellow_cards": int(yellow_cards),
        "items": breakdown,
    }


def build_habit_debrief(
    item_diagnostics: list[dict[str, Any]],
    *,
    skill_name: str,
    yellow_cards: int = 0,
    total_items: int = 5,
) -> dict[str, str]:
    """Generate a concise, deterministic ($0) Coach's Takeaway naming the student's recurring reading habit."""
    done = len(item_diagnostics)
    if done == 0:
        return {
            "pattern": "incomplete",
            "headline": "Coach's Takeaway",
            "body": f"You stopped before finishing any questions on {skill_name}. Next time, read Part 1 carefully and try Question 1 in your own words to get rolling.",
        }

    u = sum(1 for d in item_diagnostics if d.get("outcome") == "unaided")
    g = sum(1 for d in item_diagnostics if d.get("outcome") == "guided")
    x = sum(1 for d in item_diagnostics if d.get("outcome") == "miss")
    wc = sum(1 for d in item_diagnostics if d.get("wc"))
    partials = sum(1 for d in item_diagnostics if d.get("a1") == "partial")
    off_targets = sum(1 for d in item_diagnostics if d.get("a1") == "true_off_target")
    skips = sum(1 for d in item_diagnostics if d.get("a1") in ("refusal", "off_task"))
    cp_items = sum(1 for d in item_diagnostics if d.get("a1") == "copy_paste" or d.get("yc", 0) > 0)

    if done < total_items:
        return {
            "pattern": "stopped_early",
            "headline": "Coach's Takeaway — Paused Mid-Lesson",
            "body": (
                f"You completed {done} of {total_items} questions ({u} unaided, {g} with coaching). "
                "When you restart, aim to finish all 5 questions in one sitting so your progress carries forward."
            ),
        }

    if u == done and yellow_cards == 0:
        return {
            "pattern": "strong_unaided",
            "headline": "Coach's Takeaway — Strong Independent Reading",
            "body": (
                f"You nailed all {done} questions on {skill_name} on your first try without needing highlights. "
                "Keep up that habit of checking your draft against the passage evidence before sending."
            ),
        }

    if yellow_cards >= 2 or cp_items >= 2:
        return {
            "pattern": "copy_paste_habit",
            "headline": "Coach's Takeaway — Put Ideas in Your Own Words",
            "body": (
                f"You triggered {yellow_cards} copy-paste warnings today. "
                "Next lesson, look away from the passage for two seconds after reading the evidence and explain the idea in plain words as if telling a classmate."
            ),
        }

    if skips >= 2:
        return {
            "pattern": "try1_skip_habit",
            "headline": "Coach's Takeaway — Trust Your First Read",
            "body": (
                f"You skipped Try 1 on {skips} questions before seeing the highlighted line, which lowered your assignment score even when you got it right on Try 2. "
                "Next lesson, write your best first read on Try 1 before leaning on the highlight—you often know more than you think."
            ),
        }

    if off_targets >= 2:
        return {
            "pattern": "true_off_target_pattern",
            "headline": "Coach's Takeaway — Match the Exact Question",
            "body": (
                f"{off_targets} times today you pulled a real fact from the paragraph that answered a slightly different question than the one asked. "
                "Next lesson, check your draft against the exact verb in the question before hitting Send."
            ),
        }

    if partials >= 2 and x <= 1:
        return {
            "pattern": "partial_pattern",
            "headline": "Coach's Takeaway — Finish Both Halves on Try 1",
            "body": (
                f"You were consistently on the right track—{partials} times you caught the first piece on Try 1 and completed the reasoning once the evidence was highlighted. "
                "Next lesson, re-read the prompt once after drafting so you don't leave off the 'why' or second half."
            ),
        }

    if x >= 2 and wc >= 2:
        return {
            "pattern": "recognition_vs_writing_gap",
            "headline": "Coach's Takeaway — Turning Clues Into Your Own Words",
            "body": (
                f"You spotted the right reading on {wc} of {x} A/B weigh-ins after missing the open tries—that shows you recognize the evidence, and the main stretch is putting it into your own sentence. "
                "Next lesson, name the key detail first, then add one short 'so...' or 'because...' phrase explaining what it shows."
            ),
        }

    if u >= 3 and x == 0:
        return {
            "pattern": "steady_mastery",
            "headline": "Coach's Takeaway — Strong Reading with Clean Recovery",
            "body": (
                f"You answered {u} of {done} questions independently on {skill_name} and used the highlighted evidence cleanly to recover on the rest. "
                "Next lesson, click to bookmark a proving line as you read so even more questions click on Try 1."
            ),
        }

    if g >= 2:
        return {
            "pattern": "guided_growth",
            "headline": "Coach's Takeaway — Good Use of Highlighted Evidence",
            "body": (
                f"You landed {u} unaided and recovered on {g} more once the proving line was highlighted—showing you can reason from the text when focused on the right spot. "
                "Next lesson, pause to re-read the key paragraph in the left pane before sending Try 1."
            ),
        }

    if x >= 3:
        return {
            "pattern": "tough_passage",
            "headline": "Coach's Takeaway — Slow Down With the Reading Tip",
            "body": (
                f"This passage pushed hard on {skill_name} today ({u} unaided, {g} coached, {x} missed), and you stayed with it through all {done} questions. "
                "Next lesson, use each question's Reading Tip as a quick checklist before you read the paragraph and bookmark key lines as you go."
            ),
        }

    return {
        "pattern": "balanced_effort",
        "headline": "Coach's Takeaway — Solid Effort Across the Passage",
        "body": (
            f"You finished {skill_name} with {u} unaided, {g} coached, and {x} missed. "
            "Next lesson, check both the Reading Tip and the exact wording of the question before sending Try 1."
        ),
    }


def anchor_code(results: list[str]) -> str:
    """Return unambiguous Q1 anchor outcome: 'u', 'g', 'x', or '-' if not yet answered."""
    if not results:
        return "-"
    return ANCHOR_CODES[results[0]]


def items_code(results: list[str]) -> str:
    """Return per-question outcome sequence (e.g. 'uugxu'), or '-' if none completed."""
    if not results:
        return "-"
    return "".join(ANCHOR_CODES[r] for r in results)


SCRIPT = {
    "not_yet": "No rush. Click Start Reading (or type read) whenever you're ready.",
    "bridge": "Let's move on to the next question.",
    "stop_confirm": "Stop here? Type yes and I will end the lesson and generate your signed summary ticket.",
    "two_choice_remind": "Pick A or B (or click one of the two choices above) so we can lock this in and move on.",
}

DECLINE_WORDS = {"no", "nope", "not yet", "cancel"}
REFUSAL_WORDS = {
    "",
    "idk",
    "idn",
    "dunno",
    "i don't know",
    "i dont know",
    "dont know",
    "don't know",
    "no idea",
    "i have no idea",
    "not sure",
    "i'm not sure",
    "im not sure",
    "no",
    "nope",
    "huh",
    "?",
    "pass",
    "skip",
}
STOP_COMMANDS = {"stop", "quit", "end", "i want to stop", "stop lesson", "end lesson"}
YES_WORDS = {"yes", "y", "yeah", "yep", "ok", "okay", "sure"}

MAX_STUDENT_INPUT_CHARS = 1200
MAX_OFF_TASK_REDIRECTS_PER_ITEM = 2
MAX_CHALLENGES_PER_LESSON = 2
MAX_CHALLENGE_DEFENSE_CHARS = 600


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def is_refusal(text: str) -> bool:
    norm = re.sub(r"[\s.!]+$", "", text.strip().lower())
    return norm in REFUSAL_WORDS or len(_tokens(norm)) == 0


def is_near_copy(student_text: str, reference_text: str, run_length: int = 8) -> bool:
    """Deterministic near-copy helper (8-word consecutive run or >=85% same-length overlap)."""
    s_toks = _tokens(student_text)
    t_toks = _tokens(reference_text)
    if len(s_toks) < 4 or not t_toks:
        return False

    if len(s_toks) >= run_length and len(t_toks) >= run_length:
        ref_ngrams = {tuple(t_toks[i : i + run_length]) for i in range(len(t_toks) - run_length + 1)}
        for i in range(len(s_toks) - run_length + 1):
            if tuple(s_toks[i : i + run_length]) in ref_ngrams:
                return True

    if len(s_toks) >= 6 and abs(len(s_toks) - len(t_toks)) <= 2:
        t_set = set(t_toks)
        overlap = sum(1 for tok in s_toks if tok in t_set) / len(s_toks)
        if overlap >= 0.85:
            return True

    return False


def is_passage_copy(student_text: str, passage_text: str) -> tuple[bool, str]:
    """Detect when a student copies and pastes directly from the passage.

    Balances precision and fairness:
    - Does NOT flag short factual quotes or domain phrases (e.g. "crash rates per vehicle mile").
    - Flags:
      1. Any verbatim consecutive run of >= 10 words lifted from the passage, OR
      2. Any verbatim consecutive run of >= 8 words that makes up >= 50% of the student's answer, OR
      3. High sentence-level lift (>= 8 words and >= 85% token match to a single passage sentence,
         catching a copy-paste with 1-2 words swapped).
    """
    s_toks = _tokens(student_text)
    p_toks = _tokens(passage_text)
    if len(s_toks) < 8 or len(p_toks) < 8:
        return False, ""

    # 1. Longest consecutive verbatim token run shared with passage
    longest_run = 0
    for run_len in (10, 8):
        if len(s_toks) >= run_len and len(p_toks) >= run_len:
            p_ngrams = {tuple(p_toks[i : i + run_len]) for i in range(len(p_toks) - run_len + 1)}
            for i in range(len(s_toks) - run_len + 1):
                if tuple(s_toks[i : i + run_len]) in p_ngrams:
                    longest_run = max(longest_run, run_len)
                    break

    if longest_run >= 10:
        return True, "Verbatim copy-paste of 10+ consecutive words from the passage."

    if longest_run >= 8 and (longest_run / len(s_toks)) >= 0.50:
        return True, "Verbatim copy-paste of 8+ consecutive words making up most of the answer."

    # 2. Single-sentence near-copy (catches copying a sentence and swapping 1-2 words)
    sentences = [s.strip() for s in re.split(r"[.!?]+", passage_text) if s.strip()]
    for sent in sentences:
        sent_toks = _tokens(sent)
        if len(sent_toks) < 8:
            continue
        if abs(len(s_toks) - len(sent_toks)) <= 3:
            sent_set = set(sent_toks)
            overlap = sum(1 for tok in s_toks if tok in sent_set) / len(s_toks)
            if overlap >= 0.85:
                return True, f"Near-verbatim sentence copy ({int(overlap * 100)}% word match to a passage sentence)."

    return False, ""


def parse_two_choice(student_text: str, options: list[dict[str, str]]) -> str | None:
    """Deterministically parse Choice A / B from click or typed input."""
    raw = student_text.strip().lower()
    clean = re.sub(r"[^a-z0-9\s]", "", raw).strip()
    valid_keys = {opt["key"].upper(): opt["text"].lower() for opt in options}

    # Exact letter or "choice a" / "option b" / "a"
    m = re.match(r"^(?:choice|option)?\s*([a-b])$", clean)
    if m and m.group(1).upper() in valid_keys:
        return m.group(1).upper()

    # Check if student pasted a distinctive chunk of one option text
    if len(clean) >= 10:
        matches = [k for k, txt in valid_keys.items() if clean in re.sub(r"[^a-z0-9\s]", "", txt)]
        if len(matches) == 1:
            return matches[0]
    return None


@dataclass
class SessionState:
    lesson_id: str
    phase: str = "READY"  # READY | ATTEMPT_1 | ATTEMPT_2 | TWO_CHOICE | STOP_CONFIRM | DONE | STOPPED
    item_index: int = 0
    attempt_1_text: str = ""
    attempt_1_verdict: str = ""
    attempt_1_feedback: str = ""
    attempt_2_text: str = ""
    attempt_2_verdict: str = ""
    attempt_2_feedback: str = ""
    two_choice_reminded: bool = False
    yellow_card_used: bool = False
    yellow_cards: int = 0
    item_yellow_cards: int = 0
    off_task_count: int = 0
    challenges_used: int = 0
    challenges_upheld: int = 0
    challenge_used_on_item: bool = False
    spot_status: str = ""  # "" | "hunting" | "found_1" | "found_2" | "revealed" | "auto_highlight"
    spot_attempts: int = 0
    spot_missed_ids: list[str] = field(default_factory=list)
    spot_narrowed: bool = False
    item_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    results: list[str] = field(default_factory=list)  # "unaided" | "guided" | "miss"
    weigh_in_caught: int = 0
    weigh_in_items: list[int] = field(default_factory=list)  # 0-based indices caught on Turn 3
    shown_parts: list[str] = field(default_factory=list)
    prev_phase_before_stop: str = "ATTEMPT_1"
    carry: str = DEFAULT_CARRY

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "phase": self.phase,
            "item_index": self.item_index,
            "attempt_1_text": self.attempt_1_text,
            "attempt_1_verdict": self.attempt_1_verdict,
            "attempt_1_feedback": self.attempt_1_feedback,
            "attempt_2_text": self.attempt_2_text,
            "attempt_2_verdict": self.attempt_2_verdict,
            "attempt_2_feedback": self.attempt_2_feedback,
            "two_choice_reminded": self.two_choice_reminded,
            "yellow_card_used": self.yellow_card_used,
            "yellow_cards": self.yellow_cards,
            "item_yellow_cards": self.item_yellow_cards,
            "off_task_count": self.off_task_count,
            "challenges_used": self.challenges_used,
            "challenges_upheld": self.challenges_upheld,
            "challenge_used_on_item": self.challenge_used_on_item,
            "spot_status": self.spot_status,
            "spot_attempts": self.spot_attempts,
            "spot_missed_ids": self.spot_missed_ids,
            "spot_narrowed": self.spot_narrowed,
            "item_diagnostics": self.item_diagnostics,
            "results": self.results,
            "weigh_in_caught": self.weigh_in_caught,
            "weigh_in_items": self.weigh_in_items,
            "shown_parts": self.shown_parts,
            "prev_phase_before_stop": self.prev_phase_before_stop,
            "carry": self.carry,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionState":
        payload = dict(data)
        payload.setdefault("off_task_count", 0)
        payload.setdefault("attempt_1_feedback", "")
        payload.setdefault("attempt_2_text", "")
        payload.setdefault("attempt_2_verdict", "")
        payload.setdefault("attempt_2_feedback", "")
        payload.setdefault("challenges_used", 0)
        payload.setdefault("challenges_upheld", 0)
        payload.setdefault("challenge_used_on_item", False)
        payload.setdefault("item_yellow_cards", 0)
        payload.setdefault("spot_status", "")
        payload.setdefault("spot_attempts", 0)
        payload.setdefault("spot_missed_ids", [])
        payload.setdefault("spot_narrowed", False)
        payload.setdefault("item_diagnostics", [])
        return cls(**payload)


class TokenSigner:
    """Stateless HMAC-SHA256 signer for session state & completion tickets."""

    def __init__(self, secret: str):
        self._secret = secret.encode("utf-8")

    def _sig(self, payload_b64: str) -> str:
        return hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()[:24]

    def sign_state(self, state: SessionState) -> str:
        raw = json.dumps(state.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii")
        return f"{b64}.{self._sig(b64)}"

    def verify_state(self, token: str) -> SessionState:
        if "." not in token:
            raise ValueError("Malformed state token.")
        b64, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sig(b64)):
            raise ValueError("Invalid state token signature (tampered or wrong secret).")
        raw = base64.urlsafe_b64decode(b64.encode("ascii"))
        return SessionState.from_dict(json.loads(raw.decode("utf-8")))

    def _timestamp_mask(self, *, lesson_id: str, item_seq: str, carry: str) -> int:
        digest = hmac.new(
            self._secret,
            f"ts:{lesson_id}:{item_seq}:{carry}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return int.from_bytes(digest[:5], "big")

    def encode_timestamp(self, timestamp: int, *, lesson_id: str, item_seq: str, carry: str) -> str:
        """Encode a Unix timestamp (seconds) into a 10-char opaque per-ticket hex code."""
        ts = int(timestamp)
        if ts < 0 or ts > 0xFFFFFFFFFF:
            raise ValueError(f"Timestamp out of 40-bit range: {ts}")
        masked = ts ^ self._timestamp_mask(lesson_id=lesson_id, item_seq=item_seq, carry=carry)
        return f"{masked:010x}"

    def decode_timestamp(self, encoded: str, *, lesson_id: str, item_seq: str, carry: str) -> int:
        """Decode a 10-char opaque per-ticket hex timestamp back to Unix seconds."""
        raw = str(encoded).strip().lower()
        if len(raw) != 10 or any(ch not in "0123456789abcdef" for ch in raw):
            raise ValueError("Malformed opaque ticket timestamp.")
        masked = int(raw, 16)
        return masked ^ self._timestamp_mask(lesson_id=lesson_id, item_seq=item_seq, carry=carry)

    def sign_ticket(self, state: SessionState, stopped: bool = False, *, timestamp: int | None = None) -> str:
        u = sum(1 for r in state.results if r == "unaided")
        g = sum(1 for r in state.results if r == "guided")
        x = sum(1 for r in state.results if r == "miss")
        done = len(state.results)
        assert u + g + x == done  # Guaranteed by construction
        anchor = anchor_code(state.results)
        item_seq = items_code(state.results)
        ts = int(time.time()) if timestamp is None else int(timestamp)
        t_hex = self.encode_timestamp(ts, lesson_id=state.lesson_id, item_seq=item_seq, carry=state.carry)
        body = (
            f"v5|from={state.lesson_id}|done={done}|u={u}|g={g}|x={x}"
            f"|wc={state.weigh_in_caught}|yc={state.yellow_cards}|an={anchor}|items={item_seq}|carry={state.carry}|t={t_hex}"
        )
        if stopped:
            body += "|stop=1"
        sig = hmac.new(self._secret, body.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
        return f"{body}|sig={sig}"

    def verify_ticket(self, ticket: str) -> dict[str, Any]:
        if "|sig=" not in ticket:
            raise ValueError("Unsigned ticket.")
        body, sig = ticket.rsplit("|sig=", 1)
        expected = hmac.new(self._secret, body.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Ticket signature mismatch.")
        parts = body.split("|")
        fields: dict[str, Any] = {"version": parts[0]}
        for part in parts[1:]:
            k, v = part.split("=", 1)
            fields[k] = v
        if "t" in fields:
            fields["completed_at"] = self.decode_timestamp(
                str(fields["t"]),
                lesson_id=str(fields.get("from", "")),
                item_seq=str(fields.get("items", "-")),
                carry=str(fields.get("carry", DEFAULT_CARRY)),
            )
        return fields

    def sign_launch(self, payload: dict[str, Any], *, ttl_seconds: int | None = None) -> str:
        """Sign a stateless HMAC-SHA256 teacher/progression launch token (zero DB, zero PII)."""
        body = dict(payload)
        if ttl_seconds is not None and ttl_seconds > 0:
            body["exp"] = int(time.time()) + int(ttl_seconds)
        raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii")
        sig = hmac.new(self._secret, f"launch:{b64}".encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return f"l1.{b64}.{sig}"

    def verify_launch(self, token: str, *, now: int | None = None) -> dict[str, Any]:
        """Verify a signed launch token and enforce optional expiry and not-before timestamps."""
        parts = token.strip().split(".")
        if len(parts) != 3 or parts[0] != "l1":
            raise ValueError("Malformed launch token.")
        _, b64, sig = parts
        expected = hmac.new(self._secret, f"launch:{b64}".encode("ascii"), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid launch token signature.")
        data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid launch payload.")
        current_ts = int(time.time()) if now is None else int(now)
        nbf = data.get("nbf")
        if nbf is not None and current_ts < int(nbf):
            raise ValueError("Launch link is not active yet.")
        exp = data.get("exp")
        if exp is not None and current_ts > int(exp):
            raise ValueError("Launch link has expired.")
        return data

    def sign_teacher_cookie(self, *, ttl_seconds: int = 8 * 3600) -> str:
        """Sign a stateless HttpOnly cookie proving teacher PIN login."""
        exp = int(time.time()) + max(60, int(ttl_seconds))
        body = f"t1.{exp}"
        sig = hmac.new(self._secret, f"teacher:{body}".encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return f"{body}.{sig}"

    def verify_teacher_cookie(self, cookie: str | None, *, now: int | None = None) -> bool:
        if not cookie:
            return False
        parts = cookie.strip().split(".")
        if len(parts) != 3 or parts[0] != "t1":
            return False
        body = f"{parts[0]}.{parts[1]}"
        expected = hmac.new(self._secret, f"teacher:{body}".encode("ascii"), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(parts[2], expected):
            return False
        try:
            exp = int(parts[1])
        except ValueError:
            return False
        current_ts = int(time.time()) if now is None else int(now)
        return current_ts <= exp


def format_source_notice(meta: dict[str, Any]) -> str:
    """Format the student-facing source attribution & license notice cleanly."""
    attribution = str(meta.get("attribution", "")).strip()
    lic = str(meta.get("license", "")).strip()
    if lic and lic.lower() not in attribution.lower():
        # Avoid duplicating "public domain" when already stated in attribution
        if not ("public domain" in lic.lower() and "public domain" in attribution.lower()):
            return f"Source note: {attribution} | License: {lic}"
    return f"Source note: {attribution}"


class LessonEngine:
    def __init__(self, lesson: dict[str, Any], grader: SemanticGrader, signer: TokenSigner):
        self.lesson = lesson
        self.grader = grader
        self.signer = signer
        self.items: list[dict[str, Any]] = lesson["items"]

    @classmethod
    def from_file(cls, path: str | Path, grader: SemanticGrader, signer: TokenSigner) -> "LessonEngine":
        lesson = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(lesson, grader, signer)

    def _passage_for_item(self, item: dict[str, Any]) -> tuple[str, str]:
        part_key = item["show_part"]
        passage = self.lesson["passage"]
        if part_key == "all":
            ordered = [passage[k] for k in sorted(passage.keys())]
            return "Full Passage", "\n\n".join(ordered)
        label = f"Passage — {part_key.replace('_', ' ').title()}"
        return label, passage[part_key]

    def _build_item_display(self, state: SessionState) -> dict[str, Any]:
        item = self.items[state.item_index]
        part_key = item["show_part"]
        label, text = self._passage_for_item(item)
        should_show_passage = (part_key == "all") or (part_key not in state.shown_parts)
        if should_show_passage and part_key not in state.shown_parts:
            state.shown_parts.append(part_key)
        return {
            "item_number": state.item_index + 1,
            "total_items": len(self.items),
            "item_type": item["type"],
            "passage_label": label if should_show_passage else None,
            "passage_text": text if should_show_passage else None,
            "prompt": item["prompt"],
            "watch_for": item.get("watch_for"),
            "turn_label": "Try 1 of 2",
        }

    def _build_two_choices_view(self, item: dict[str, Any]) -> dict[str, Any]:
        tc = item["two_choices"]
        return {
            "prompt": tc["prompt"],
            "options": [{"key": opt["key"], "text": opt["text"]} for opt in tc["options"]],
            "turn_label": "Turn 3 of 3 — Weigh Two Choices",
        }

    def _turn_number(self, phase: str) -> int:
        return {"ATTEMPT_1": 1, "ATTEMPT_2": 2, "TWO_CHOICE": 3}.get(phase, 0)

    def start(self, carry: str = DEFAULT_CARRY) -> dict[str, Any]:
        state = SessionState(lesson_id=self.lesson["lesson_id"], phase="READY", carry=carry)
        return self._response(
            state=state,
            messages=[],
            debug={"handler": "deterministic:opening_briefing", "used_llm": False, "reason": "Session initialized with skill framing."},
        )

    def step(self, state_token: str, student_input: str) -> dict[str, Any]:
        state = self.signer.verify_state(state_token)
        text = student_input.strip()
        lower = text.lower()

        if state.phase in ("DONE", "STOPPED"):
            return self._response(
                state=state,
                messages=[{"role": "tutor", "kind": "tutor", "text": "This lesson is already finished. Click Restart to try again."}],
                debug={"handler": "deterministic:terminal", "used_llm": False},
            )

        # 1. Opening gate
        if state.phase == "READY":
            if lower in DECLINE_WORDS:
                return self._response(
                    state=state,
                    messages=[{"role": "tutor", "kind": "tutor", "text": SCRIPT["not_yet"]}],
                    debug={"handler": "deterministic:declined_start", "used_llm": False},
                )
            state.phase = "ATTEMPT_1"
            item_view = self._build_item_display(state)
            return self._response(
                state=state,
                messages=[{"role": "tutor", "kind": "meta", "text": format_source_notice(self.lesson["meta"])}],
                item_view=item_view,
                debug={"handler": "deterministic:open_lesson", "used_llm": False, "reason": "Opened item 1."},
            )

        # 2. Stop confirmation flow
        if state.phase == "STOP_CONFIRM":
            if lower in YES_WORDS:
                state.phase = "STOPPED"
                ticket = self.signer.sign_ticket(state, stopped=True)
                return self._response(
                    state=state,
                    messages=[{
                        "role": "tutor",
                        "kind": "tutor",
                        "text": f"We'll stop here. Completed {len(state.results)} of {len(self.items)}.",
                    }],
                    ticket=ticket,
                    debug={"handler": "deterministic:stop_confirmed", "used_llm": False},
                )
            state.phase = state.prev_phase_before_stop
            item = self.items[state.item_index]
            two_choices_view = self._build_two_choices_view(item) if state.phase == "TWO_CHOICE" else None
            return self._response(
                state=state,
                messages=[{"role": "tutor", "kind": "tutor", "text": f"Continuing. Question: {item['prompt']}"}],
                two_choices_view=two_choices_view,
                debug={"handler": "deterministic:stop_cancelled", "used_llm": False},
            )

        if lower in STOP_COMMANDS:
            state.prev_phase_before_stop = state.phase
            state.phase = "STOP_CONFIRM"
            return self._response(
                state=state,
                messages=[{"role": "tutor", "kind": "tutor", "text": SCRIPT["stop_confirm"]}],
                debug={"handler": "deterministic:stop_prompt", "used_llm": False},
            )

        # Hard deterministic input cap ($0) before any LLM grading call
        if len(text) > MAX_STUDENT_INPUT_CHARS:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Input Too Long",
                    "text": (
                        f"Your response is over the {MAX_STUDENT_INPUT_CHARS:,}-character limit for short answers. "
                        "Trim it down to your main point in 2–4 concise sentences and send it again."
                    ),
                }],
                debug={
                    "handler": "deterministic:input_too_long",
                    "used_llm": False,
                    "verdict": "off_task",
                    "reason": f"Student input ({len(text)} chars) exceeded MAX_STUDENT_INPUT_CHARS ({MAX_STUDENT_INPUT_CHARS}).",
                },
            )

        item = self.items[state.item_index]
        passage_excerpt = self._shown_passage_text(state, item)

        if state.phase == "ATTEMPT_1":
            return self._handle_attempt_1(state, item, passage_excerpt, text)
        if state.phase == "ATTEMPT_2":
            return self._handle_attempt_2(state, item, passage_excerpt, text)
        if state.phase == "TWO_CHOICE":
            return self._handle_two_choice(state, item, text)

        raise ValueError(f"Unknown session phase: {state.phase}")

    def _shown_passage_text(self, state: SessionState, item: dict[str, Any]) -> str:
        """Return all passage chunks revealed so far (without spoiling later unread parts)."""
        part_key = item["show_part"]
        passage = self.lesson["passage"]
        if part_key == "all":
            return "\n\n".join(passage[k] for k in sorted(passage.keys()))
        keys = list(state.shown_parts)
        if part_key not in keys:
            keys.append(part_key)
        ordered = [k for k in sorted(passage.keys()) if k in keys]
        if not ordered:
            return passage[part_key]
        return "\n\n".join(passage[k] for k in ordered)

    def _full_passage_text(self) -> str:
        passage = self.lesson["passage"]
        return "\n\n".join(passage[k] for k in sorted(passage.keys()))

    def _handle_copy_paste(
        self,
        state: SessionState,
        item: dict[str, Any],
        attempt_number: int,
        reason: str,
        handler: str,
        used_llm: bool,
        custom_feedback: str | None = None,
        extra_debug: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Yellow Card flow for copy-pasting from the passage.

        - 1st copy-paste on an item: Yellow Card warning! Calls the student out clearly
          and asks them to answer in their own words (keeps their current try).
        - 2nd copy-paste on the same item: Counts as a foul / failed attempt so a student
          cannot stall the 3-turn cap by repeatedly pasting.
        """
        state.yellow_cards += 1
        state.item_yellow_cards += 1
        debug = {
            "handler": handler,
            "used_llm": used_llm,
            "verdict": "copy_paste",
            "reason": reason,
            **(extra_debug or {}),
        }

        if not state.yellow_card_used:
            state.yellow_card_used = True
            msg = custom_feedback or (
                "Hold up — that looks copied straight from the passage. "
                "You need to show *your* understanding, not paste the author's sentence. "
                "Put the idea in your own words as if you were explaining it to a classmate, and try again."
            )
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "yellow_card",
                    "badge": "YELLOW CARD — Copy-Paste Detected",
                    "text": msg,
                }],
                debug=debug,
            )

        # Second copy-paste on the same question -> counts as a failed attempt!
        if attempt_number == 1:
            state.phase = "ATTEMPT_2"
            state.attempt_1_text = "(copied from passage)"
            state.attempt_1_verdict = "copy_paste"
            state.attempt_1_feedback = ""
            self._init_attempt_2_spot(state)
            msg = (
                "That's a second copy-paste on this question, so this counts as your first try. "
                "Use the passage evidence to explain the answer in your own words — keep it short and natural."
            )
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "yellow_card",
                    "badge": "SECOND YELLOW — Try 1 Used",
                    "text": msg,
                    "clue": item["target_clue"],
                }],
                debug=debug,
            )

        # Second copy-paste during Attempt 2 -> immediately record miss + Two-Choice weigh-in
        state.attempt_2_verdict = "copy_paste"
        msg = (
            "That's another copy-paste from the passage, so we have to record this question as a miss. "
            "Weigh the two choices below so you still walk away with the reasoning."
        )
        return self._enter_two_choice(state, item, miss_message=msg, debug=debug)

    def _scaffolding_tier(self) -> str:
        return scaffolding_tier_for_grade(self.lesson["meta"].get("target_grade"))

    def _init_attempt_2_spot(self, state: SessionState) -> None:
        """Auto-highlight proving line(s) in place on Try 2 across all bands (consistent, zero friction)."""
        state.spot_attempts = 0
        state.spot_missed_ids = []
        state.spot_status = "auto_highlight"
        state.spot_narrowed = False

    def _advance_or_finish(
        self,
        state: SessionState,
        outcome: str | None,
        messages: list[dict[str, Any]],
        debug: dict[str, Any],
    ) -> dict[str, Any]:
        if outcome is not None:
            state.results.append(outcome)

        # Persist compact per-item diagnostic record (feeds Grade Card & Workstream C debrief/triage)
        final_outcome = outcome if outcome is not None else (
            state.results[state.item_index] if state.item_index < len(state.results) else "miss"
        )
        if final_outcome == "unaided":
            a1_verdict = "correct"
            a2_verdict = ""
            spot_outcome = "unaided"
        else:
            a1_verdict = state.attempt_1_verdict or "miss"
            a2_verdict = "correct" if final_outcome == "guided" else (state.attempt_2_verdict or "miss")
            spot_outcome = (
                state.spot_status
                if state.spot_status in ("auto_highlight", "found_1", "found_2", "revealed")
                else "skipped"
            )
        state.item_diagnostics.append({
            "item": state.item_index + 1,
            "outcome": final_outcome,
            "a1": a1_verdict,
            "a2": a2_verdict,
            "spot": spot_outcome,
            "wc": state.item_index in state.weigh_in_items,
            "yc": state.item_yellow_cards,
        })

        state.item_index += 1
        state.attempt_1_text = ""
        state.attempt_1_verdict = ""
        state.attempt_1_feedback = ""
        state.attempt_2_text = ""
        state.attempt_2_verdict = ""
        state.attempt_2_feedback = ""
        state.two_choice_reminded = False
        state.yellow_card_used = False
        state.item_yellow_cards = 0
        state.off_task_count = 0
        state.challenge_used_on_item = False
        state.spot_status = ""
        state.spot_attempts = 0
        state.spot_missed_ids = []
        state.spot_narrowed = False

        if state.item_index >= len(self.items):
            state.phase = "DONE"
            ticket = self.signer.sign_ticket(state, stopped=False)
            messages.append({
                "role": "tutor",
                "kind": "ok",
                "text": "That wraps up the reading. Call your teacher over to review your grade and signed exit ticket for credit.",
            })
            return self._response(state=state, messages=messages, ticket=ticket, debug=debug)

        state.phase = "ATTEMPT_1"
        messages.append({"role": "tutor", "kind": "meta", "text": SCRIPT["bridge"]})
        item_view = self._build_item_display(state)
        return self._response(state=state, messages=messages, item_view=item_view, debug=debug)

    def _handle_off_task(
        self,
        state: SessionState,
        item: dict[str, Any],
        attempt_number: int,
        feedback: str,
        debug: dict[str, Any],
    ) -> dict[str, Any]:
        """Sandboxed off-task / prompt-injection redirect with a hard per-item cap.

        Never writes off-task text into attempt_1_text so grading stays clean.
        """
        state.off_task_count += 1
        redirect_text = feedback or "Let's stay focused on the reading — give your best answer to the question using the passage."
        if state.off_task_count <= MAX_OFF_TASK_REDIRECTS_PER_ITEM:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Back to the Reading",
                    "text": redirect_text,
                    "reanchor": item["prompt"],
                }],
                debug=debug,
            )

        # Repeated off-task spam exhausts the free redirect cap and counts as a turn
        if attempt_number == 1:
            state.phase = "ATTEMPT_2"
            state.attempt_1_text = ""
            state.attempt_1_verdict = "off_task"
            state.attempt_1_feedback = ""
            self._init_attempt_2_spot(state)
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Try 1 Used — Back to the Reading",
                    "text": f"{redirect_text} Since we've had several off-task messages, this counts as your first try — check the passage evidence and answer.",
                    "reanchor": item["prompt"],
                    "clue": item["target_clue"],
                }],
                debug=debug,
            )

        state.attempt_2_verdict = "off_task"
        miss_msg = (
            f"{redirect_text} Since we've stayed off-task on your second try, we'll record this one as a miss — "
            "pick Choice A or B below so we can keep moving."
        )
        return self._enter_two_choice(state, item, miss_message=miss_msg, debug=debug)

    def _handle_side_question(
        self,
        state: SessionState,
        item: dict[str, Any],
        attempt_number: int,
        feedback: str,
        debug: dict[str, Any],
    ) -> dict[str, Any]:
        """Sandboxed Tutor Aside for honest on-target questions (Hard Turn Nudge).

        Answers the student's question directly in a sandboxed aside without mixing
        it into `attempt_1_text` / `previous_attempt`, counts as a coaching nudge
        (Hard Turn Nudge), and gently re-anchors back into the main reading thread.
        """
        aside_text = feedback or "Good question — take a look at the highlighted line below and focus on what the author shows directly in that part."
        if attempt_number == 1:
            state.phase = "ATTEMPT_2"
            # Intentionally keep attempt_1_text empty so the side question NEVER mixes into Try 2 grading!
            state.attempt_1_text = ""
            state.attempt_1_verdict = "side_question"
            state.attempt_1_feedback = ""
            self._init_attempt_2_spot(state)
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "aside",
                    "badge": "Tutor Aside — Counts as Nudge (Try 1)",
                    "text": aside_text,
                    "reanchor": item["prompt"],
                    "clue": item["target_clue"],
                }],
                debug=debug,
            )

        # On Try 2, answer their honest question directly in the sandboxed aside,
        # then close the 2-attempt open window cleanly into Turn 3 (Two-Choice weigh-in).
        state.attempt_2_verdict = "side_question"
        state.results.append("miss")
        state.phase = "TWO_CHOICE"
        state.two_choice_reminded = False
        return self._response(
            state=state,
            messages=[
                {
                    "role": "tutor",
                    "kind": "aside",
                    "badge": "Tutor Aside",
                    "text": aside_text,
                },
                {
                    "role": "tutor",
                    "kind": "miss",
                    "text": (
                        "Since that used your second turn on this question, we'll record this one as a miss. "
                        "Weigh the two choices below to lock in the passage evidence and move on."
                    ),
                },
            ],
            two_choices_view=self._build_two_choices_view(item),
            debug=debug,
        )

    def _enter_two_choice(
        self,
        state: SessionState,
        item: dict[str, Any],
        miss_message: str,
        debug: dict[str, Any],
    ) -> dict[str, Any]:
        """Record the miss immediately after 2 failed attempts and present A vs B weigh-in."""
        state.results.append("miss")
        state.phase = "TWO_CHOICE"
        state.two_choice_reminded = False
        return self._response(
            state=state,
            messages=[{"role": "tutor", "kind": "miss", "text": miss_message}],
            two_choices_view=self._build_two_choices_view(item),
            debug=debug,
        )

    def _handle_attempt_1(
        self,
        state: SessionState,
        item: dict[str, Any],
        passage_excerpt: str,
        student_text: str,
    ) -> dict[str, Any]:
        # Fast deterministic refusal/blank check ($0) -> Coaching Nudge 1 with in-place highlight
        if is_refusal(student_text):
            state.phase = "ATTEMPT_2"
            state.attempt_1_text = student_text
            state.attempt_1_verdict = "refusal"
            state.attempt_1_feedback = ""
            self._init_attempt_2_spot(state)
            nudge = (
                "No problem — let's zero in on one part of the text together. "
                "Re-read the highlighted line in the passage and give it a try in your own words."
            )
            return self._response(
                state=state,
                messages=[{"role": "tutor", "kind": "coach", "text": nudge, "clue": item["target_clue"]}],
                debug={
                    "handler": "deterministic:refusal_nudge_1",
                    "used_llm": False,
                    "verdict": "miss",
                    "reason": "Blank or refusal on Try 1; gave text-pointer coaching nudge ($0).",
                },
            )

        # Layer 1: Instant $0 deterministic passage copy-paste detector -> Yellow Card!
        copied, copy_reason = is_passage_copy(student_text, self._full_passage_text())
        if copied:
            return self._handle_copy_paste(
                state=state,
                item=item,
                attempt_number=1,
                reason=copy_reason,
                handler="deterministic:copy_paste_yellow_card",
                used_llm=False,
            )

        res: GradeResult = self.grader.grade_and_coach(
            skill_name=self.lesson["meta"]["skill_name"],
            learning_goal=self.lesson["meta"]["learning_goal"],
            attempt_number=1,
            passage_excerpt=passage_excerpt,
            prompt=item["prompt"],
            target_clue=item["target_clue"],
            coaching_guidance=item.get("coaching_guidance", ""),
            grading_rubric=item["grading"],
            student_answer=student_text,
            target_grade=self.lesson["meta"].get("target_grade"),
        )
        debug = {
            "handler": f"coach_grader:{res.backend}",
            "used_llm": res.used_llm,
            "verdict": res.verdict,
            "reason": res.reason,
            "latency_ms": res.latency_ms,
            "prompt_chars": res.prompt_chars,
            "est_tokens": round(res.prompt_chars / 4),
            "grader_payload": res.raw_payload,
        }

        # Layer 2: LLM caught sneaky lightly-rearranged copy-paste -> Yellow Card!
        if res.verdict == "copy_paste":
            return self._handle_copy_paste(
                state=state,
                item=item,
                attempt_number=1,
                reason=res.reason,
                handler=f"coach_grader:{res.backend}:copy_paste",
                used_llm=res.used_llm,
                custom_feedback=res.student_feedback,
                extra_debug={
                    "latency_ms": res.latency_ms,
                    "prompt_chars": res.prompt_chars,
                    "est_tokens": round(res.prompt_chars / 4),
                    "grader_payload": res.raw_payload,
                },
            )

        # Sandboxed off-task redirect & on-target Tutor Aside (never pollute grading flow)
        if res.verdict == "off_task":
            return self._handle_off_task(state, item, 1, res.student_feedback, debug)
        if res.verdict == "side_question":
            return self._handle_side_question(state, item, 1, res.student_feedback, debug)

        if res.verdict == "correct":
            return self._advance_or_finish(
                state,
                outcome="unaided",
                messages=[{"role": "tutor", "kind": "ok", "text": res.student_feedback}],
                debug=debug,
            )

        # Any non-correct verdict (true_off_target, partial, or miss) counts as Turn 1 -> Attempt 2
        state.phase = "ATTEMPT_2"
        state.attempt_1_text = student_text
        state.attempt_1_verdict = res.verdict
        state.attempt_1_feedback = res.student_feedback
        self._init_attempt_2_spot(state)
        return self._response(
            state=state,
            messages=[{
                "role": "tutor",
                "kind": "coach",
                "text": res.student_feedback,
                "clue": item["target_clue"],
                "verdict_tag": res.verdict,
            }],
            debug=debug,
        )

    def _handle_attempt_2(
        self,
        state: SessionState,
        item: dict[str, Any],
        passage_excerpt: str,
        student_text: str,
    ) -> dict[str, Any]:
        # Fast deterministic refusal/blank check ($0) -> record miss & move to Two-Choice
        if is_refusal(student_text):
            state.attempt_2_verdict = "refusal"
            msg = (
                "We'll record this one as a miss since we didn't get a second try in. "
                "Before we move on, weigh these two choices to see how the text clue connects to the question."
            )
            return self._enter_two_choice(
                state,
                item,
                miss_message=msg,
                debug={
                    "handler": "deterministic:refusal_attempt_2_miss",
                    "used_llm": False,
                    "verdict": "miss",
                    "reason": "Blank or refusal on Try 2; recorded as miss and opened two-choice weigh-in ($0).",
                },
            )

        # Layer 1: Instant $0 deterministic passage copy-paste detector -> Yellow Card!
        copied, copy_reason = is_passage_copy(student_text, self._full_passage_text())
        if copied:
            return self._handle_copy_paste(
                state=state,
                item=item,
                attempt_number=2,
                reason=copy_reason,
                handler="deterministic:copy_paste_yellow_card",
                used_llm=False,
            )

        res: GradeResult = self.grader.grade_and_coach(
            skill_name=self.lesson["meta"]["skill_name"],
            learning_goal=self.lesson["meta"]["learning_goal"],
            attempt_number=2,
            passage_excerpt=passage_excerpt,
            prompt=item["prompt"],
            target_clue=item["target_clue"],
            coaching_guidance=item.get("coaching_guidance", ""),
            grading_rubric=item["grading"],
            student_answer=student_text,
            previous_attempt=state.attempt_1_text,
            previous_coaching=state.attempt_1_feedback or None,
            target_grade=self.lesson["meta"].get("target_grade"),
        )
        debug = {
            "handler": f"coach_grader:{res.backend}",
            "used_llm": res.used_llm,
            "verdict": res.verdict,
            "reason": res.reason,
            "latency_ms": res.latency_ms,
            "prompt_chars": res.prompt_chars,
            "est_tokens": round(res.prompt_chars / 4),
            "grader_payload": res.raw_payload,
        }

        if res.verdict == "copy_paste":
            return self._handle_copy_paste(
                state=state,
                item=item,
                attempt_number=2,
                reason=res.reason,
                handler=f"coach_grader:{res.backend}:copy_paste",
                used_llm=res.used_llm,
                custom_feedback=res.student_feedback,
                extra_debug={
                    "latency_ms": res.latency_ms,
                    "prompt_chars": res.prompt_chars,
                    "est_tokens": round(res.prompt_chars / 4),
                    "grader_payload": res.raw_payload,
                },
            )

        # Sandboxed off-task redirect & on-target Tutor Aside on Try 2
        if res.verdict == "off_task":
            return self._handle_off_task(state, item, 2, res.student_feedback, debug)
        if res.verdict == "side_question":
            return self._handle_side_question(state, item, 2, res.student_feedback, debug)

        if res.verdict == "correct":
            return self._advance_or_finish(
                state,
                outcome="guided",
                messages=[{"role": "tutor", "kind": "ok", "text": res.student_feedback}],
                debug=debug,
            )

        # 2nd failed attempt -> immediately recorded as miss; ensure feedback clearly notes miss + why
        miss_msg = res.student_feedback
        if "miss" not in miss_msg.lower():
            miss_msg = f"Recorded as a miss — {miss_msg}"
        state.attempt_2_text = student_text
        state.attempt_2_verdict = res.verdict
        state.attempt_2_feedback = miss_msg
        return self._enter_two_choice(state, item, miss_message=miss_msg, debug=debug)

    def _handle_two_choice(
        self,
        state: SessionState,
        item: dict[str, Any],
        student_text: str,
    ) -> dict[str, Any]:
        """Turn 3 of 3 (final step after a miss): deterministic $0 A-vs-B weigh-in, then always move on."""
        tc = item["two_choices"]
        correct_key = tc["correct_key"].upper()
        explanation = item["grading"]["miss_explanation"]

        if is_refusal(student_text):
            msg = f"That stays a miss. Here's why the evidence points to Choice {correct_key}: {explanation}"
            return self._advance_or_finish(
                state,
                outcome=None,  # Miss already recorded after Attempt 2
                messages=[{"role": "tutor", "kind": "miss", "text": msg}],
                debug={
                    "handler": "deterministic:two_choice_refusal",
                    "used_llm": False,
                    "verdict": "miss",
                    "reason": "Student skipped weigh-in; explained why and moved on ($0).",
                },
            )

        picked = parse_two_choice(student_text, tc["options"])
        if picked is None:
            if not state.two_choice_reminded:
                state.two_choice_reminded = True
                return self._response(
                    state=state,
                    messages=[{"role": "tutor", "kind": "tutor", "text": SCRIPT["two_choice_remind"]}],
                    two_choices_view=self._build_two_choices_view(item),
                    debug={
                        "handler": "deterministic:two_choice_invalid_remind",
                        "used_llm": False,
                        "reason": "Input was not A or B; reminded once.",
                    },
                )
            msg = f"That stays a miss. Choice {correct_key} is the one backed by the passage: {explanation}"
            return self._advance_or_finish(
                state,
                outcome=None,
                messages=[{"role": "tutor", "kind": "miss", "text": msg}],
                debug={
                    "handler": "deterministic:two_choice_invalid_advance",
                    "used_llm": False,
                    "verdict": "miss",
                    "reason": "Unrecognized input twice on weigh-in; explained and advanced ($0).",
                },
            )

        if picked == correct_key:
            state.weigh_in_caught += 1
            if state.item_index not in state.weigh_in_items:
                state.weigh_in_items.append(state.item_index)
            msg = (
                f"Yes — Choice {correct_key} is the one backed by the passage. {tc['why_right']} "
                "(This question stays recorded as a miss from your first two tries, and now you've got the reasoning.)"
            )
            return self._advance_or_finish(
                state,
                outcome=None,
                messages=[{"role": "tutor", "kind": "ok", "text": msg}],
                debug={
                    "handler": "deterministic:two_choice_caught",
                    "used_llm": False,
                    "verdict": "weigh_in_caught",
                    "reason": f"Student selected correct Choice {correct_key} on Turn 3 weigh-in ($0).",
                },
            )

        msg = f"Still a miss — {tc['why_wrong']}"
        return self._advance_or_finish(
            state,
            outcome=None,
            messages=[{"role": "tutor", "kind": "miss", "text": msg}],
            debug={
                "handler": "deterministic:two_choice_missed",
                "used_llm": False,
                "verdict": "miss",
                "reason": f"Student picked Choice {picked} instead of {correct_key}; explained why and advanced ($0).",
            },
        )

    def _build_question_rail(self, state: SessionState) -> list[dict[str, Any]]:
        """Build per-question progress & face-indicator statuses for the student rail."""
        active_phase = state.prev_phase_before_stop if state.phase == "STOP_CONFIRM" else state.phase
        in_progress = active_phase in ("ATTEMPT_1", "ATTEMPT_2", "TWO_CHOICE")
        rail: list[dict[str, Any]] = []
        for idx in range(len(self.items)):
            is_current = in_progress and idx == state.item_index
            if is_current:
                if active_phase == "ATTEMPT_1":
                    status, note = "attempt_1", "In progress"
                elif active_phase == "ATTEMPT_2":
                    status, note = "attempt_2", "Try 2 — check the clue"
                else:
                    status, note = "weigh_in", "Weigh A vs B"
            elif idx < len(state.results):
                res = state.results[idx]
                if res == "unaided":
                    status, note = "unaided", "On your own"
                elif res == "guided":
                    status, note = "guided", "Got it with a nudge"
                elif idx in state.weigh_in_items:
                    status, note = "miss_caught", "Saw the clue"
                else:
                    status, note = "miss", "Tough one"
            else:
                status, note = "upcoming", ""
            rail.append({
                "number": idx + 1,
                "label": f"Question {idx + 1}",
                "status": status,
                "note": note,
                "current": is_current,
            })
        return rail

    def _revealed_passages(self, state: SessionState) -> list[dict[str, str]]:
        """Return passage chunks revealed so far in reading order (never exposes unread parts)."""
        passage = self.lesson["passage"]
        ordered_keys = sorted(
            passage.keys(),
            key=lambda k: (int(m.group(1)), k) if (m := re.match(r"^part_(\d+)$", k)) else (9999, k),
        )
        if "all" in state.shown_parts:
            visible = ordered_keys
        else:
            visible = [k for k in ordered_keys if k in state.shown_parts]
        return [
            {
                "key": k,
                "label": k.replace("_", " ").title(),
                "text": passage[k],
            }
            for k in visible
        ]

    def _has_defensible_attempt(self, state: SessionState) -> bool:
        """True if the student submitted at least one real open answer (not blank/refusal/copy-paste)."""
        for txt in (state.attempt_1_text, state.attempt_2_text):
            cleaned = txt.strip()
            if cleaned and cleaned != "(copied from passage)" and not is_refusal(cleaned):
                return True
        return False

    def _challenge_info(self, state: SessionState) -> dict[str, Any]:
        remaining = max(0, MAX_CHALLENGES_PER_LESSON - state.challenges_used)
        allowed = (
            state.phase == "TWO_CHOICE"
            and remaining > 0
            and not state.challenge_used_on_item
            and self._has_defensible_attempt(state)
        )
        return {
            "allowed": allowed,
            "used": state.challenges_used,
            "remaining": remaining,
            "max_per_lesson": MAX_CHALLENGES_PER_LESSON,
            "used_on_item": state.challenge_used_on_item,
            "max_chars": MAX_CHALLENGE_DEFENSE_CHARS,
        }

    def challenge(self, state_token: str, defense_text: str) -> dict[str, Any]:
        """Single-shot Replay Official review of a recorded miss (max 2 per lesson, max 1 per item).

        Strictly audits what the student already wrote on Try 1 + Try 2 before the two choices appeared.
        Upheld -> flips the miss to 'guided' and advances immediately.
        Denied -> call stands; student finishes the A/B weigh-in.
        """
        state = self.signer.verify_state(state_token)
        text = defense_text.strip()

        if state.phase != "TWO_CHOICE":
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Challenge Unavailable",
                    "text": "You can only challenge a call right after a question is recorded as a miss.",
                }],
                debug={"handler": "deterministic:challenge_wrong_phase", "used_llm": False},
            )

        item = self.items[state.item_index]
        tc_view = self._build_two_choices_view(item)

        if state.challenge_used_on_item:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Challenge Already Used",
                    "text": "You already used a challenge on this question — the ruling is final. Pick Choice A or B below to move on.",
                }],
                two_choices_view=tc_view,
                debug={"handler": "deterministic:challenge_already_used_on_item", "used_llm": False},
            )

        if state.challenges_used >= MAX_CHALLENGES_PER_LESSON:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "No Challenges Left",
                    "text": f"You've used all {MAX_CHALLENGES_PER_LESSON} challenges for this lesson. Pick Choice A or B below to move on.",
                }],
                two_choices_view=tc_view,
                debug={"handler": "deterministic:challenge_cap_reached", "used_llm": False},
            )

        if not self._has_defensible_attempt(state):
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Nothing to Defend",
                    "text": "A challenge only reviews an answer you already wrote on Try 1 or Try 2. Pick Choice A or B below to move on.",
                }],
                two_choices_view=tc_view,
                debug={"handler": "deterministic:challenge_no_defensible_attempt", "used_llm": False},
            )

        if is_refusal(text) or len(text) < 8:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Explain Your Case",
                    "text": "To challenge the call, briefly explain which part of your Try 1 or Try 2 answer matched the passage (no challenge was used yet).",
                }],
                two_choices_view=tc_view,
                debug={"handler": "deterministic:challenge_too_short", "used_llm": False},
            )

        if len(text) > MAX_CHALLENGE_DEFENSE_CHARS:
            return self._response(
                state=state,
                messages=[{
                    "role": "tutor",
                    "kind": "redirect",
                    "badge": "Defense Too Long",
                    "text": f"Keep your challenge under {MAX_CHALLENGE_DEFENSE_CHARS:,} characters and point directly to what you already wrote (no challenge was used yet).",
                }],
                two_choices_view=tc_view,
                debug={"handler": "deterministic:challenge_too_long", "used_llm": False},
            )

        # Spend the challenge slot (max 1 per item, max 2 per lesson)
        state.challenges_used += 1
        state.challenge_used_on_item = True

        passage_excerpt = self._shown_passage_text(state, item)
        res: ChallengeResult = self.grader.review_challenge(
            skill_name=self.lesson["meta"]["skill_name"],
            learning_goal=self.lesson["meta"]["learning_goal"],
            passage_excerpt=passage_excerpt,
            prompt=item["prompt"],
            target_clue=item["target_clue"],
            coaching_guidance=item.get("coaching_guidance", ""),
            grading_rubric=item["grading"],
            attempt_1=state.attempt_1_text,
            attempt_1_coaching=state.attempt_1_feedback,
            attempt_2=state.attempt_2_text,
            miss_reason_given=state.attempt_2_feedback,
            two_choices_options=item["two_choices"]["options"],
            student_defense=text,
            target_grade=self.lesson["meta"].get("target_grade"),
        )
        debug = {
            "handler": f"challenge_judge:{res.backend}",
            "used_llm": res.used_llm,
            "verdict": f"challenge_{res.ruling}",
            "reason": res.reason,
            "latency_ms": res.latency_ms,
            "prompt_chars": res.prompt_chars,
            "est_tokens": round(res.prompt_chars / 4),
            "grader_payload": res.raw_payload,
        }

        if res.ruling == "upheld":
            state.challenges_upheld += 1
            if state.item_index < len(state.results) and state.results[state.item_index] == "miss":
                state.results[state.item_index] = "guided"
            return self._advance_or_finish(
                state,
                outcome=None,
                messages=[{
                    "role": "tutor",
                    "kind": "ok",
                    "badge": "CHALLENGE UPHELD — Call Overturned",
                    "text": res.student_feedback,
                }],
                debug=debug,
            )

        return self._response(
            state=state,
            messages=[{
                "role": "tutor",
                "kind": "challenge_denied",
                "badge": "CHALLENGE DENIED — Call Stands",
                "text": res.student_feedback,
            }],
            two_choices_view=tc_view,
            debug=debug,
        )

    def spot_evidence(
        self,
        state_token: str,
        *,
        sentence_id: str | None = None,
        reveal: bool = False,
    ) -> dict[str, Any]:
        """Deterministic $0 handler for 2-click 'Spot the Line' evidence finding on Try 2.

        - Bands 7-9: Paragraph spotlight is active immediately; student gets 2 clicks or 'Show me the line'.
        - Bands 10-12: Full revealed passage on Click 1; Click 1 miss narrows to the target paragraph;
          Click 2 miss (or 'Show me the line') reveals the exact target_clue in place.
        - Multi-segment (`...`) clues: hitting ANY segment succeeds and highlights companion segments too.
        """
        state = self.signer.verify_state(state_token)
        if state.phase != "ATTEMPT_2" or state.spot_status != "hunting" or state.item_index >= len(self.items):
            return self._response(
                state=state,
                messages=[],
                debug={"handler": "deterministic:spot_noop", "used_llm": False},
            )

        item = self.items[state.item_index]
        structured = segment_passage_parts(self._revealed_passages(state))
        clue_targets = locate_clue_targets(item["target_clue"], structured)
        valid_sids = {
            sent["sid"]
            for part in structured
            for para in part["paragraphs"]
            for sent in para["sentences"]
        }

        if reveal:
            state.spot_status = "revealed"
            state.spot_narrowed = True
            fb = "Highlighted the proving line in the passage — read it in context and answer in your own words."
            return self._response(
                state=state,
                messages=[],
                spot_feedback=fb,
                debug={
                    "handler": "deterministic:spot_reveal",
                    "used_llm": False,
                    "spot_status": state.spot_status,
                },
            )

        sid = (sentence_id or "").strip()
        if not sid or sid not in valid_sids:
            return self._response(
                state=state,
                messages=[],
                spot_feedback="Click a sentence directly inside the passage to check it.",
                debug={"handler": "deterministic:spot_invalid_sid", "used_llm": False},
            )

        if sid in state.spot_missed_ids:
            return self._response(
                state=state,
                messages=[],
                spot_feedback="You already checked that sentence — try a different line, or click 'Show me the line'.",
                debug={"handler": "deterministic:spot_duplicate_miss", "used_llm": False},
            )

        if sid in clue_targets["sentence_ids"]:
            state.spot_attempts += 1
            state.spot_status = "found_1" if state.spot_attempts == 1 else "found_2"
            state.spot_narrowed = True
            if clue_targets["segment_count"] > 1:
                fb = (
                    "Good eye — you found the evidence! Notice how it connects to the companion highlighted line too. "
                    "Now answer in your own words."
                )
            else:
                fb = "Good eye — you spotted the proving line! Now answer in your own words."
            return self._response(
                state=state,
                messages=[],
                spot_feedback=fb,
                debug={
                    "handler": "deterministic:spot_hit",
                    "used_llm": False,
                    "spot_status": state.spot_status,
                    "spot_attempts": state.spot_attempts,
                },
            )

        # Missed click
        state.spot_attempts += 1
        state.spot_missed_ids.append(sid)
        if state.spot_attempts >= 2:
            state.spot_status = "revealed"
            state.spot_narrowed = True
            fb = "Close — I've highlighted the proving line in the passage for you. Read it in context and give Try 2 your best shot."
            return self._response(
                state=state,
                messages=[],
                spot_feedback=fb,
                debug={
                    "handler": "deterministic:spot_miss_reveal",
                    "used_llm": False,
                    "spot_status": state.spot_status,
                    "spot_attempts": state.spot_attempts,
                },
            )

        was_narrowed = state.spot_narrowed
        state.spot_narrowed = True
        para_hint = self._format_paragraph_hint(structured, clue_targets["paragraph_ids"])
        if not was_narrowed and para_hint:
            fb = f"Closer — check {para_hint} (spotlighted in blue). 1 click left, or click 'Show me the line'."
        else:
            fb = "Not quite that sentence — try one more line inside the spotlighted paragraph, or click 'Show me the line'."
        return self._response(
            state=state,
            messages=[],
            spot_feedback=fb,
            debug={
                "handler": "deterministic:spot_miss_narrow",
                "used_llm": False,
                "spot_status": state.spot_status,
                "spot_attempts": state.spot_attempts,
                "spot_narrowed": state.spot_narrowed,
            },
        )

    @staticmethod
    def _format_paragraph_hint(structured: list[dict[str, Any]], paragraph_ids: list[str]) -> str:
        if not paragraph_ids:
            return ""
        pid_set = set(paragraph_ids)
        labels: list[str] = []
        multi_part = len(structured) > 1
        for part in structured:
            for para in part["paragraphs"]:
                if para["pid"] in pid_set:
                    if multi_part:
                        labels.append(f"{part['label']}, Paragraph {para['index']}")
                    else:
                        labels.append(f"Paragraph {para['index']}")
        if not labels:
            return ""
        if len(labels) == 1:
            return labels[0]
        return f"{labels[0]} and {labels[1]}"

    def _build_workbench_view(
        self,
        state: SessionState,
        *,
        spot_feedback: str | None = None,
    ) -> dict[str, Any]:
        """Build the stateless Reading Workbench view (zero spoilers on unread parts or unspotted clues)."""
        revealed = self._revealed_passages(state)
        structured = segment_passage_parts(revealed)
        tier = self._scaffolding_tier()
        active_phase = state.prev_phase_before_stop if state.phase == "STOP_CONFIRM" else state.phase
        has_active_item = active_phase in ("ATTEMPT_1", "ATTEMPT_2", "TWO_CHOICE") and state.item_index < len(self.items)
        item = self.items[state.item_index] if has_active_item else None

        spot_active = bool(has_active_item and active_phase == "ATTEMPT_2" and state.spot_status == "hunting")
        highlighted_sids: list[str] = []
        spotlight_pids: list[str] = []
        highlight_style = ""
        vocab_target: dict[str, Any] | None = None
        banner = spot_feedback or ""

        if item is not None:
            if active_phase == "ATTEMPT_1":
                # Keep Try 1 100% clean unmarked prose across all skills and bands
                # so students read the passage without visual shortcuts.
                pass
            elif active_phase == "ATTEMPT_2":
                clue_targets = locate_clue_targets(item["target_clue"], structured)
                if spot_active:
                    if state.spot_narrowed:
                        spotlight_pids = list(clue_targets["paragraph_ids"])
                    if not banner:
                        clicks_left = max(0, 2 - state.spot_attempts)
                        clicks_word = "try" if clicks_left == 1 else "tries"
                        if state.spot_narrowed:
                            banner = f"Spot the Line — Click the proving sentence in the spotlighted paragraph ({clicks_left} {clicks_word} left)."
                        else:
                            banner = f"Spot the Line — Click the sentence in the passage that proves the answer ({clicks_left} {clicks_word} left)."
                else:
                    highlighted_sids = list(clue_targets["sentence_ids"])
                    highlight_style = "found" if state.spot_status in ("found_1", "found_2") else "clue"
                    if not banner:
                        if state.spot_status == "auto_highlight":
                            banner = "Key evidence highlighted in context — re-read it and answer in your own words."
                        elif state.spot_status in ("found_1", "found_2"):
                            banner = "Evidence found — now explain the answer in your own words."
                        elif state.spot_status == "revealed":
                            banner = "Proving line highlighted — read it in context and answer in your own words."
            elif active_phase == "TWO_CHOICE":
                clue_targets = locate_clue_targets(item["target_clue"], structured)
                highlighted_sids = list(clue_targets["sentence_ids"])
                highlight_style = "weigh_in"
                if not banner:
                    banner = "Compare the highlighted passage evidence against Choice A and Choice B."

        return {
            "tier": tier,
            "active_part_key": item["show_part"] if item is not None else None,
            "spot_active": spot_active,
            "spot_status": state.spot_status,
            "spot_clicks_remaining": max(0, 2 - state.spot_attempts) if spot_active else 0,
            "spot_narrowed": bool(state.spot_narrowed) if spot_active else False,
            "spotlight_paragraph_ids": spotlight_pids,
            "highlighted_sentence_ids": highlighted_sids,
            "highlight_style": highlight_style,
            "missed_sentence_ids": list(state.spot_missed_ids) if active_phase == "ATTEMPT_2" else [],
            "vocab_target": vocab_target,
            "banner": banner,
            "parts": strip_internal_fields(structured),
        }

    def _response(
        self,
        state: SessionState,
        messages: list[dict[str, Any]],
        item_view: dict[str, Any] | None = None,
        two_choices_view: dict[str, Any] | None = None,
        ticket: str | None = None,
        debug: dict[str, Any] | None = None,
        spot_feedback: str | None = None,
    ) -> dict[str, Any]:
        u = sum(1 for r in state.results if r == "unaided")
        g = sum(1 for r in state.results if r == "guided")
        x = sum(1 for r in state.results if r == "miss")
        summary = None
        if state.phase in ("DONE", "STOPPED"):
            grade = compute_lesson_grade(
                state.item_diagnostics,
                total_items=len(self.items),
                yellow_cards=state.yellow_cards,
            )
            debrief = build_habit_debrief(
                state.item_diagnostics,
                skill_name=self.lesson["meta"]["skill_name"],
                yellow_cards=state.yellow_cards,
                total_items=len(self.items),
            )
            summary = {
                "done": len(state.results),
                "total": len(self.items),
                "unaided": u,
                "guided": g,
                "missed": x,
                "weigh_in_caught": state.weigh_in_caught,
                "yellow_cards": state.yellow_cards,
                "challenges_used": state.challenges_used,
                "challenges_upheld": state.challenges_upheld,
                "item_diagnostics": list(state.item_diagnostics),
                "grade": grade,
                "debrief": debrief,
            }
        return {
            "state_token": self.signer.sign_state(state),
            "phase": state.phase,
            "turn": self._turn_number(state.phase),
            "max_turns": 3,
            "lesson_meta": {
                "lesson_id": self.lesson["lesson_id"],
                "title": self.lesson["meta"]["title"],
                "band_label": self.lesson["meta"]["band_label"],
                "skill": self.lesson["meta"]["skill"],
                "skill_name": self.lesson["meta"]["skill_name"],
                "learning_goal": self.lesson["meta"]["learning_goal"],
                "skill_frame": self.lesson["meta"]["skill_frame"],
            },
            "skill_guide": resolve_skill_guide(self.lesson),
            "revealed_passages": self._revealed_passages(state),
            "workbench": self._build_workbench_view(state, spot_feedback=spot_feedback),
            "progress": {
                "item_index": min(state.item_index + 1, len(self.items)),
                "total_items": len(self.items),
                "done": len(state.results),
            },
            "challenge": self._challenge_info(state),
            "question_rail": self._build_question_rail(state),
            "messages": messages,
            "item_view": item_view,
            "two_choices_view": two_choices_view,
            "summary": summary,
            "ticket": ticket,
            "inspector": {
                "phase": state.phase,
                "turn": self._turn_number(state.phase),
                "results": state.results,
                "item_diagnostics": list(state.item_diagnostics),
                "counts": {
                    "done": len(state.results),
                    "u": u,
                    "g": g,
                    "x": x,
                    "wc": state.weigh_in_caught,
                    "yc": state.yellow_cards,
                    "ch": state.challenges_used,
                    "chu": state.challenges_upheld,
                    "anchor": anchor_code(state.results),
                },
                "grader_backend": self.grader.backend,
                **(debug or {}),
            },
        }
