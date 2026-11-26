"""Stateless bounded reading-coach grader for short-answer items.

Design goal:
- The deterministic engine (engine.py) owns state, turn caps (max 3 turns),
  passage display, two-choice weigh-ins, honest miss accounting, and signed tokens.
- This module performs ONE stateless structured LLM call per open student answer
  and returns strict JSON:
      {
        "verdict": "correct" | "true_off_target" | "partial" | "miss",
        "reason": "<concise internal rationale for the inspector>",
        "student_feedback": "<1-3 concise sentences spoken directly to the student>"
      }

Zero third-party dependencies (uses Python stdlib urllib.request).
Supports:
- xAI API           (XAI_API_KEY or XAI_KEY, default model grok-4.3)
- Gemini API        (GEMINI_API_KEY)
- OpenAI-compatible (OPENAI_API_KEY or DEEPSEEK_API_KEY + optional GRADER_BASE_URL)
- Anthropic API     (ANTHROPIC_API_KEY)
- Local heuristic   (no API key required — demonstrates all 4 verdicts offline)
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


VALID_VERDICTS = ("correct", "true_off_target", "partial", "miss", "copy_paste")

SYSTEM_PROMPT = """# Persona
You are a sharp, calm, respectful reading coach inside a structured guided reading lesson.

# Audience
Middle-school and high-school students (Grades 6-12).
- The payload includes an internal `target_grade` (the passage's reading-band level, e.g., 5 through 12).
- Use `target_grade` ONLY to calibrate sentence clarity and vocabulary simplicity (plain, short sentences at Bands 5-7; sharper analytical phrasing at Bands 9-12).
- NEVER drop your persona to elementary/grade-school register. Even at Band 5 or 6, you are speaking to a middle-school or high-school student: never talk down, never use babyish praise ("Good job, buddy!", "Gold star!", cutesy exclamation marks), and never make the reader feel small.

# Restrictions
- Never mention `target_grade`, reading level, rubrics, JSON, or internal labels to the student.
- On `attempt_number == 1`, NEVER reveal, complete, or paraphrase `core_idea`.
- On `true_off_target`, NEVER open with "Wrong", "Incorrect", or "Not quite" — validate what is true from the passage first, then redirect.
- Keep `student_feedback` concise: 1-3 natural sentences spoken directly to the student.
- Return ONLY valid JSON with keys in this exact order: "reason", "verdict", "student_feedback".

# Task
Evaluate ONE student response against the rubric and write tailored coaching feedback for the exact `attempt_number`:

1. First write "reason": one concise internal sentence weighing `student_answer` against `passage_excerpt`, `target_clue`, `core_idea`, `accept_ideas`, `require_both_parts`, `not_required`, and `coaching_guidance`. Decide carefully between:
   - "copy_paste": The student copied a sentence or long clause directly from `passage_excerpt` (even swapping 1-2 words) instead of answering in their own words. Do NOT use "copy_paste" when a student writes their own explanation using short factual terms or numbers from the passage (e.g., "$4 million", "34%", "crash rates per vehicle mile").
   - "correct": The student expresses `core_idea` (or any `accept_idea`) in their own words, even informally or with spelling errors (and honors any normalization notes in `coaching_guidance`). If `require_both_parts` is true, both parts must be present. Ignore details in `not_required`.
   - "true_off_target": The student stated something GENUINELY TRUE from the passage (or a real detail), BUT it does not answer the specific question or connect to `target_clue`.
   - "partial": The student is on the right track or answered one of two required parts, but left out a key link or the second half.
   - "miss": Wrong or opposite claim, unsupported guess, or does not answer the question.

2. Next output "verdict": one of "correct", "true_off_target", "partial", "miss", or "copy_paste".

3. Finally write "student_feedback":
   - If verdict == "copy_paste": Call it out directly and fairly (like a yellow card in a game) and ask them to put the idea in their own words (1-2 sentences). Never give away `core_idea`.
   - If verdict == "correct": Briefly affirm what they got right in their own words and reinforce the reading move (1-2 sentences).
   - If `attempt_number == 1` and verdict in ("true_off_target", "partial", "miss") (COACHING TURN — NEVER REVEAL `core_idea`):
     * "true_off_target": First validate what is true in what they wrote, then point their eyes to `target_clue` and ask one focused guiding question so THEY make the connection.
     * "partial": Affirm the exact piece they nailed, then point them to `target_clue` and ask one short guiding question for the missing piece.
     * "miss": Stay calm and steady (never harsh), point them directly to `target_clue`, and ask one focused guiding question tailored to the skill.
   - If `attempt_number == 2` and verdict in ("true_off_target", "partial", "miss") (MISS EXPLANATION — ENGINE RECORDS A MISS AND OPENS TWO-CHOICE WEIGH-IN):
     * Calmly let the student know this counts as a miss, explain in 1-2 specific sentences WHY their answer missed what the question needed (comparing what they wrote with the evidence), and invite them to weigh the two choices below without reciting the answer key verbatim.

# Style
Direct, steady, peer-respectful middle/high-school coaching tone. Plain, accessible sentences at lower `target_grade` bands; crisp analytical phrasing at upper bands. Warm without being sugary; honest without being harsh.
"""


@dataclass
class GradeResult:
    verdict: str  # "correct" | "true_off_target" | "partial" | "miss"
    reason: str
    student_feedback: str
    backend: str
    used_llm: bool
    latency_ms: int
    prompt_chars: int
    raw_payload: dict[str, Any] | None = None


def build_grading_payload(
    *,
    skill_name: str,
    learning_goal: str,
    attempt_number: int,
    passage_excerpt: str,
    prompt: str,
    target_clue: str,
    coaching_guidance: str,
    grading_rubric: dict[str, Any],
    student_answer: str,
    previous_attempt: str | None = None,
    target_grade: int | None = None,
) -> dict[str, Any]:
    """Build the minimal, stateless coaching + grading payload (~500-700 tokens)."""
    payload: dict[str, Any] = {
        "skill": skill_name,
        "learning_goal": learning_goal,
        "attempt_number": attempt_number,
        "question": prompt,
        "target_clue": target_clue,
        "coaching_guidance": coaching_guidance,
        "core_idea": grading_rubric["core_idea"],
        "accept_ideas": grading_rubric.get("accept_ideas", []),
        "require_both_parts": bool(grading_rubric.get("require_both_parts", False)),
        "not_required": grading_rubric.get("not_required", []),
        "passage_excerpt": passage_excerpt,
        "student_answer": student_answer,
    }
    if target_grade is not None:
        payload["target_grade"] = int(target_grade)
    if previous_attempt:
        payload["previous_attempt"] = previous_attempt
    return payload


def detect_backend(requested: str | None = None) -> str:
    if requested and requested != "auto":
        return requested
    if os.environ.get("XAI_API_KEY") or os.environ.get("XAI_KEY"):
        return "xai"
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "local"


def _http_json(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int = 25) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    merged_headers = {"User-Agent": "reading-lesson-prototype/2.0", **headers}
    req = urllib.request.Request(url, data=data, headers=merged_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise ValueError(f"HTTP {exc.code}: {detail}") from exc


def _extract_json(text: str) -> dict[str, str]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    obj = json.loads(text)
    verdict = str(obj.get("verdict", "miss")).strip().lower()
    if verdict not in VALID_VERDICTS:
        verdict = "miss"
    return {
        "verdict": verdict,
        "reason": str(obj.get("reason", "")).strip(),
        "student_feedback": str(obj.get("student_feedback", "")).strip(),
    }


GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "reason": {"type": "STRING"},
        "verdict": {"type": "STRING", "enum": list(VALID_VERDICTS)},
        "student_feedback": {"type": "STRING"},
    },
    "required": ["reason", "verdict", "student_feedback"],
    "propertyOrdering": ["reason", "verdict", "student_feedback"],
}


def _grade_gemini(payload: dict[str, Any]) -> tuple[str, str, str, str]:
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GRADER_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_RESPONSE_SCHEMA,
        },
    }
    resp = _http_json(url, {"Content-Type": "application/json"}, body)
    text = resp["candidates"][0]["content"]["parts"][0]["text"]
    parsed = _extract_json(text)
    return parsed["verdict"], parsed["reason"], parsed["student_feedback"], f"gemini:{model}"


def _grade_openai_compat(payload: dict[str, Any], provider: str) -> tuple[str, str, str, str]:
    if provider == "xai":
        api_key = os.environ.get("XAI_API_KEY") or os.environ["XAI_KEY"]
        base_url = os.environ.get("GRADER_BASE_URL", "https://api.x.ai/v1")
        model = os.environ.get("GRADER_MODEL", "grok-4.3")
    elif provider == "deepseek":
        api_key = os.environ["DEEPSEEK_API_KEY"]
        base_url = os.environ.get("GRADER_BASE_URL", "https://api.deepseek.com/v1")
        model = os.environ.get("GRADER_MODEL", "deepseek-chat")
    else:
        api_key = os.environ["OPENAI_API_KEY"]
        base_url = os.environ.get("GRADER_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("GRADER_MODEL", "gpt-4o-mini")

    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = _http_json(url, headers, body)
    text = resp["choices"][0]["message"]["content"]
    parsed = _extract_json(text)
    return parsed["verdict"], parsed["reason"], parsed["student_feedback"], f"{provider}:{model}"


def _grade_anthropic(payload: dict[str, Any]) -> tuple[str, str, str, str]:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    model = os.environ.get("GRADER_MODEL", "claude-3-5-haiku-latest")
    url = "https://api.anthropic.com/v1/messages"
    body = {
        "model": model,
        "max_tokens": 260,
        "temperature": 0.2,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    }
    headers = {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    resp = _http_json(url, headers, body)
    text = resp["content"][0]["text"]
    parsed = _extract_json(text)
    return parsed["verdict"], parsed["reason"], parsed["student_feedback"], f"anthropic:{model}"


def _normalize_concept_groups(raw_groups: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, grp in enumerate(raw_groups):
        if isinstance(grp, dict):
            normalized.append({"label": grp.get("label", f"part {idx + 1}"), "terms": grp.get("terms", [])})
        else:
            normalized.append({"label": f"part {idx + 1}", "terms": list(grp)})
    return normalized


def _fallback_feedback(
    verdict: str,
    attempt_number: int,
    grading_rubric: dict[str, Any],
    missing_label: str | None = None,
) -> str:
    if verdict == "correct":
        return f"Nice work. {grading_rubric['confirm']}"
    if attempt_number == 1:
        if verdict == "true_off_target":
            return (
                "You pulled a real detail from the passage, though it isn't the specific evidence "
                "this question is zeroing in on. Re-read the highlighted line below and give it another shot."
            )
        if verdict == "partial" and missing_label:
            return (
                f"You're partway there. Check the highlighted line below and add {missing_label} to complete your answer."
            )
        return (
            "Not quite yet — take a closer look at the highlighted line from the passage below, "
            "and use that clue to try again."
        )
    # Attempt 2 miss notice (before two-choice weigh-in)
    if missing_label:
        return (
            f"We'll record this one as a miss — your answer still left out {missing_label}. "
            "Weigh the two choices below to see how the evidence lines up."
        )
    return (
        "We'll record this one as a miss — your answer didn't quite connect the evidence to what the question asked. "
        "Weigh the two choices below to lock in the distinction."
    )


def _grade_local_heuristic(
    grading_rubric: dict[str, Any],
    student_answer: str,
    attempt_number: int,
) -> tuple[str, str, str, str]:
    """Offline fallback coach so the full teaching workflow runs with zero API keys.

    Demonstrates all four verdicts (correct, true_off_target, partial, miss)
    with tailored Try-1 coaching and Try-2 miss explanations.
    """
    ans = re.sub(r"[^a-z0-9.\s-]", " ", student_answer.lower())
    ans = re.sub(r"\s+", " ", ans).strip()
    groups = _normalize_concept_groups(grading_rubric.get("key_concepts", []))
    if not groups:
        return "miss", "No local concept groups configured.", _fallback_feedback("miss", attempt_number, grading_rubric), "local-heuristic"

    matched_idxs: list[int] = []
    for idx, grp in enumerate(groups):
        if any(t.lower() in ans for t in grp["terms"]):
            matched_idxs.append(idx)

    require_both = bool(grading_rubric.get("require_both_parts", False))

    # 1. Full match -> correct
    if len(matched_idxs) == len(groups):
        return (
            "correct",
            "Local heuristic matched all key concept groups.",
            f"Nice work. {grading_rubric['confirm']}",
            "local-heuristic",
        )
    if not require_both and len(matched_idxs) >= 1 and len(ans.split()) >= 6:
        return (
            "correct",
            "Local heuristic matched a core concept group with explanation.",
            f"Nice work. {grading_rubric['confirm']}",
            "local-heuristic",
        )

    # 2. Check true-but-off-target ("stabbed in the boat") BEFORE plain miss
    for example in grading_rubric.get("true_off_target_examples", []):
        if any(t.lower() in ans for t in example.get("terms", [])):
            note = example.get("note", "that detail is true from the passage, but it isn't the specific evidence this question targets")
            if attempt_number == 1:
                fb = (
                    f"That's true from the passage — {note}. "
                    "Look closely at the highlighted line below and see how it answers the exact question."
                )
            else:
                fb = (
                    f"We'll record this one as a miss — you spotted a real detail, but {note}. "
                    "Weigh the two choices below to see the exact link."
                )
            return "true_off_target", f"Student cited a real but off-target passage detail ({note}).", fb, "local-heuristic"

    # 3. Partial match (got one half, missed the other)
    if len(matched_idxs) >= 1:
        matched_label = groups[matched_idxs[0]]["label"]
        missing_idxs = [i for i in range(len(groups)) if i not in matched_idxs]
        missing_label = groups[missing_idxs[0]]["label"] if missing_idxs else "the full reasoning behind that detail"
        if attempt_number == 1:
            fb = (
                f"Good start — you caught {matched_label}. "
                f"Now re-read the highlighted line below and add {missing_label}."
            )
        else:
            fb = (
                f"We'll record this one as a miss — you caught {matched_label}, "
                f"but your answer still left out {missing_label}. Weigh the two choices below."
            )
        return "partial", f"Matched {matched_label}; missing {missing_label}.", fb, "local-heuristic"

    # 4. Plain miss
    first_label = groups[0]["label"]
    fb = _fallback_feedback("miss", attempt_number, grading_rubric, missing_label=first_label if attempt_number == 2 else None)
    return "miss", "Local heuristic did not find the required evidence/reasoning.", fb, "local-heuristic"


class SemanticGrader:
    def __init__(self, backend: str = "auto"):
        self.backend = detect_backend(backend)

    def grade_and_coach(
        self,
        *,
        skill_name: str,
        learning_goal: str,
        attempt_number: int,
        passage_excerpt: str,
        prompt: str,
        target_clue: str,
        coaching_guidance: str,
        grading_rubric: dict[str, Any],
        student_answer: str,
        previous_attempt: str | None = None,
        target_grade: int | None = None,
    ) -> GradeResult:
        payload = build_grading_payload(
            skill_name=skill_name,
            learning_goal=learning_goal,
            attempt_number=attempt_number,
            passage_excerpt=passage_excerpt,
            prompt=prompt,
            target_clue=target_clue,
            coaching_guidance=coaching_guidance,
            grading_rubric=grading_rubric,
            student_answer=student_answer,
            previous_attempt=previous_attempt,
            target_grade=target_grade,
        )
        prompt_chars = len(SYSTEM_PROMPT) + len(json.dumps(payload, ensure_ascii=False))
        t0 = time.perf_counter()

        if self.backend == "local":
            verdict, reason, fb, label = _grade_local_heuristic(grading_rubric, student_answer, attempt_number)
            ms = int((time.perf_counter() - t0) * 1000)
            return GradeResult(verdict, reason, fb, label, False, ms, prompt_chars, payload)

        try:
            if self.backend == "gemini":
                verdict, reason, fb, label = _grade_gemini(payload)
            elif self.backend in ("xai", "openai", "deepseek"):
                verdict, reason, fb, label = _grade_openai_compat(payload, self.backend)
            elif self.backend == "anthropic":
                verdict, reason, fb, label = _grade_anthropic(payload)
            else:
                raise ValueError(f"Unknown backend: {self.backend}")
            if not fb:
                fb = _fallback_feedback(verdict, attempt_number, grading_rubric)
            ms = int((time.perf_counter() - t0) * 1000)
            return GradeResult(verdict, reason, fb, label, True, ms, prompt_chars, payload)
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, ValueError) as exc:
            verdict, reason, fb, _ = _grade_local_heuristic(grading_rubric, student_answer, attempt_number)
            ms = int((time.perf_counter() - t0) * 1000)
            return GradeResult(
                verdict,
                f"LLM call failed ({exc}); fell back to local heuristic: {reason}",
                fb,
                f"{self.backend}->local-fallback",
                False,
                ms,
                prompt_chars,
                payload,
            )
