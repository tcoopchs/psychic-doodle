#!/usr/bin/env python3
"""Provider-agnostic, resumable Guided Reading Coach (v5) lesson factory.

CORE EDITORIAL RULE (STRICT):
  Every reading passage MUST come verbatim from a human-written source
  (Project Gutenberg, U.S. government sites like NASA/NPS/NOAA, etc.).
  The LLM NEVER drafts, rewrites, simplifies, or alters a single character
  of the reading text. If a human source has too much jargon or falls outside
  a band's flexible length/readability envelope, it is rejected untouched.

Architecture (Human-Text-Only 3-Stage Pipeline):
  Stage 1 (Deterministic Source Screener — $0):
    - Reads verbatim human-written passages from a source manifest
      (e.g., tools/human_pilot_sources.json).
    - Verifies real human attribution, flexible band length guardrails,
      part count, non-overlap, and FK readability/jargon envelope.
    - Rejects out-of-band texts cleanly (never alters the human prose) and
      suggests bands they do fit.
  Stage 2 (LLM Coaching Author — Pass B only — Runpod vLLM / xAI / Gemini / mock):
    - Given the unaltered human passage and a golden skill exemplar, builds
      learning_goal, skill_frame, and 5 progressive short_answer items
      (q1..q5) with varied question stems, verbatim target_clue strings,
      rubrics, and balanced two_choices weigh-ins.
    - Skill guides are resolved centrally from coach/skill_guides.json (with
      optional per-lesson override), saving tokens and avoiding drift.
    - Deterministic Stage 2B gate + auto-repair on items only (with a hard
      assertion that lesson["passage"] is byte-for-byte identical to the
      original human source).
  Stage 3 (Optional Independent Compliance Judge — e.g., Gemini Flash):
    - Checks educator-level quality Python cannot verify (register, skill
      rigor, distractor plausibility, evidence fit) and optionally runs 1
      item-only polish pass + re-validates Stage 2B.

Zero third-party dependencies (pure Python 3 stdlib).

Examples:
  # 1. Screen human source texts locally at $0 before starting a GPU pod
  python3 tools/lesson_factory.py --screen-only --seeds tools/human_pilot_sources.json

  # 2. Offline dry-run ($0) to verify the full pipeline locally
  python3 tools/lesson_factory.py --seeds tools/human_pilot_sources.json \\
      --out-dir staging/dry_run --backend mock --resume

  # 3. Print click-by-click Runpod vLLM setup guide
  python3 tools/lesson_factory.py --print-runpod-guide

  # 4. Pre-flight health check against a live Runpod vLLM pod
  python3 tools/lesson_factory.py --check \\
      --backend openai-compat \\
      --base-url https://<pod-id>-8000.proxy.runpod.net/v1 \\
      --model openai/gpt-oss-120b

  # 5. Run the 4-lesson human-text test batch on Runpod vLLM
  python3 tools/lesson_factory.py \\
      --seeds tools/human_pilot_sources.json \\
      --out-dir staging/pilot_runpod \\
      --backend openai-compat \\
      --base-url https://<pod-id>-8000.proxy.runpod.net/v1 \\
      --model openai/gpt-oss-120b \\
      --concurrency 4 --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coach.schema import (
    BAND_WORD_TARGETS,
    CANONICAL_SKILLS,
    BandLengthSpec,
    ValidationReport,
    count_words,
    validate_source_passage,
    validate_v5_lesson,
)

LESSONS_DIR = REPO_ROOT / "lessons"
DEFAULT_SOURCES_PATH = REPO_ROOT / "tools" / "human_pilot_sources.json"


def _load_dotenv(env_path: Path = REPO_ROOT / ".env") -> None:
    """Load simple KEY=VALUE lines from repo .env without overriding real env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

RUNPOD_SETUP_GUIDE = """
===========================================================================
  RUNPOD CLICK-BY-CLICK GUIDE — Human-Text v5 Lesson Factory (Test Batch)
===========================================================================

Note: Passages in tools/human_pilot_sources.json are 100% verbatim
human-written texts. Runpod ONLY generates the 5 coaching questions,
clues, rubrics, and two-choice weigh-ins (Pass B), so a 4-lesson test run
finishes in ~2-3 minutes once vLLM is up (~$0.50-$1.00 total on 1x H100).

STEP 0 — Screen your human source manifest locally ($0, before booting GPU)
---------------------------------------------------------------------------
    python3 tools/lesson_factory.py --screen-only \\
      --seeds tools/human_pilot_sources.json

STEP 1 — Deploy 1x H100 80GB on Runpod (~$2-$3/hr)
---------------------------------------------------------------------------
1. Go to https://www.runpod.io/console/pods  -> click "+ Deploy".
2. Pick GPU: "H100 PCIe" or "H100 SXM" (1 GPU, 80 GB VRAM).
   (On-Demand is simplest; Community Cloud is cheaper if available.)
3. Template: Click "Edit Template" / "Change Template" and use image:
       vllm/vllm-openai:v0.32.0
   - Container Disk: 30 GB
   - Volume Disk: 120 GB (for model weights; set HF_HOME=/workspace/hf)
   - Expose HTTP Ports: 8000 (set VLLM_API_KEY in Env for proxy auth)
   - Docker Start Command / Container Args:
       openai/gpt-oss-120b --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.90 --max-model-len 16384 --enable-prefix-caching --reasoning-parser openai_gptoss
4. Click "Deploy On-Demand". Wait ~3-5 min while weights download & load.
   Open "Logs" -> wait until you see: "Application startup complete."
5. Click "Connect" -> copy the HTTP Port 8000 URL:
       https://<YOUR-POD-ID>-8000.proxy.runpod.net
   Your --base-url is that URL plus `/v1`:
       https://<YOUR-POD-ID>-8000.proxy.runpod.net/v1
   (Tip: save FACTORY_BASE_URL=https://<YOUR-POD-ID>-8000.proxy.runpod.net/v1 in .env)

STEP 2 — Pre-flight health check (1 second)
---------------------------------------------------------------------------
    python3 tools/lesson_factory.py --check \\
      --backend openai-compat \\
      --base-url https://<YOUR-POD-ID>-8000.proxy.runpod.net/v1 \\
      --model openai/gpt-oss-120b

STEP 3 — Run the 4-lesson human-text test batch (resumable)
---------------------------------------------------------------------------
    python3 tools/lesson_factory.py \\
      --seeds tools/human_pilot_sources.json \\
      --out-dir staging/pilot_runpod \\
      --backend openai-compat \\
      --base-url https://<YOUR-POD-ID>-8000.proxy.runpod.net/v1 \\
      --model openai/gpt-oss-120b \\
      --concurrency 4 --resume

   (Optional: add `--judge-backend gemini --judge-model gemini-2.5-flash`
   with GEMINI_API_KEY set in .env to run Stage 3 compliance judging.)

STEP 4 — IMMEDIATELY TERMINATE THE POD
---------------------------------------------------------------------------
The moment the script finishes, go back to Runpod -> Pods and click
**TERMINATE** (the trash icon, NOT just Stop) so you stop paying for both
GPU compute and idle volume disk storage!

STEP 5 — Inspect & validate the generated lessons locally ($0)
---------------------------------------------------------------------------
    python3 -m coach.schema staging/pilot_runpod --strict-quality
    python3 -m coach.server --lesson staging/pilot_runpod/<lesson_id>.json

OPTION B (Step-Up Model): Qwen/Qwen3.5-122B-A10B (FP8) on 1x H200 or 2x H100
---------------------------------------------------------------------------
Same steps above, using `--model Qwen/Qwen3.5-122B-A10B --quantization fp8`
(and add `--tensor-parallel-size 2` if using 2x H100).
===========================================================================
""".strip()


@dataclass
class LLMResponse:
    data: dict[str, Any]
    raw_text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0


def strip_thinking_and_extract_json(text: str) -> dict[str, Any]:
    """Strip <think>...</think> blocks or markdown fences and parse the JSON object."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(cleaned[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Model response did not contain a valid JSON object: {cleaned[:240]!r}")


def _http_json(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    timeout: int = 180,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    merged_headers = {"User-Agent": "psychic-doodle-factory/2.0", **headers}
    req = urllib.request.Request(url, data=data, headers=merged_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class LLMClient:
    """Minimal stdlib client for OpenAI-compatible (Runpod vLLM/local/xAI), Gemini, and mock."""

    def __init__(
        self,
        backend: str,
        *,
        model: str = "",
        base_url: str = "",
        api_key: str = "",
        temperature: float = 0.35,
        max_tokens: int = 4096,
        timeout: int = 180,
    ):
        self.backend = backend
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

        if backend == "gemini":
            self.model = self.model or "gemini-2.5-flash"
            self.api_key = self.api_key or os.environ.get("GEMINI_API_KEY", "")
        elif backend == "openai-compat":
            self.base_url = self.base_url or os.environ.get("FACTORY_BASE_URL", "http://localhost:8000/v1").rstrip("/")
            self.api_key = self.api_key or os.environ.get("FACTORY_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
            self.model = self.model or os.environ.get("FACTORY_MODEL", "openai/gpt-oss-120b")
        elif backend == "xai":
            self.base_url = self.base_url or "https://api.x.ai/v1"
            self.api_key = self.api_key or os.environ.get("XAI_API_KEY") or os.environ.get("XAI_KEY", "")
            self.model = self.model or "grok-4.3"
        elif backend == "mock":
            self.model = self.model or "mock-offline-v2"
        else:
            raise ValueError(f"Unsupported backend: {backend!r} (choose openai-compat, gemini, xai, or mock)")

    def health_check(self) -> tuple[bool, str]:
        if self.backend == "mock":
            return True, "mock backend ready (offline deterministic Pass B generator)"
        if self.backend == "gemini":
            if not self.api_key:
                return False, "GEMINI_API_KEY is not set"
            try:
                res = self.call_json(
                    "Return JSON only.",
                    'Return {"ok": true, "ping": "pong"}',
                    temperature=0.0,
                    max_tokens=512,
                )
                return bool(res.data.get("ok")), f"gemini:{self.model} OK ({res.latency_ms}ms)"
            except Exception as exc:
                return False, f"gemini health check failed: {exc}"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        models_info = ""
        try:
            models_resp = _http_json(f"{self.base_url}/models", headers, None, method="GET", timeout=20)
            ids = [m.get("id", "") for m in models_resp.get("data", []) if isinstance(m, dict)]
            if ids:
                models_info = f"models={ids[:4]} "
                if self.model and self.model not in ids:
                    models_info += f"(WARN: requested {self.model!r} not in /models list) "
        except Exception as exc:
            models_info = f"(/models check skipped: {exc}) "

        try:
            res = self.call_json(
                "Return valid JSON only.",
                'Return {"ok": true, "ping": "pong"}',
                temperature=0.0,
                max_tokens=512,
            )
            return bool(res.data.get("ok")), f"{self.backend}:{self.model} {models_info}OK ({res.latency_ms}ms)"
        except Exception as exc:
            return False, f"{self.backend} health check failed at {self.base_url}: {exc}"

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        temp = self.temperature if temperature is None else temperature
        mtok = self.max_tokens if max_tokens is None else max_tokens
        t0 = time.perf_counter()

        if self.backend == "mock":
            data = _mock_generate(mock_context or {})
            ms = int((time.perf_counter() - t0) * 1000)
            raw = json.dumps(data, ensure_ascii=False)
            return LLMResponse(data=data, raw_text=raw, tokens_in=len(user_prompt) // 4, tokens_out=len(raw) // 4, latency_ms=ms)

        if self.backend == "gemini":
            if not self.api_key:
                raise RuntimeError("GEMINI_API_KEY is required for --backend gemini")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
            body = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temp,
                    "maxOutputTokens": mtok,
                    "responseMimeType": "application/json",
                },
            }
            resp = _http_json(url, {"Content-Type": "application/json"}, body, timeout=self.timeout)
            text = resp["candidates"][0]["content"]["parts"][0]["text"]
            usage = resp.get("usageMetadata", {})
            ms = int((time.perf_counter() - t0) * 1000)
            return LLMResponse(
                data=strip_thinking_and_extract_json(text),
                raw_text=text,
                tokens_in=int(usage.get("promptTokenCount", 0)),
                tokens_out=int(usage.get("candidatesTokenCount", 0)),
                latency_ms=ms,
            )

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        base_body: dict[str, Any] = {
            "model": self.model,
            "temperature": temp,
            "max_tokens": mtok,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body_with_rf = {**base_body, "response_format": {"type": "json_object"}}
        try:
            resp = _http_json(url, headers, body_with_rf, timeout=self.timeout)
        except RuntimeError as exc:
            if "400" in str(exc) or "response_format" in str(exc):
                resp = _http_json(url, headers, base_body, timeout=self.timeout)
            else:
                raise

        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        text = msg.get("content")
        finish_reason = choice.get("finish_reason")
        usage = resp.get("usage", {})
        ms = int((time.perf_counter() - t0) * 1000)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(
                f"Empty message.content from {self.model} "
                f"(finish_reason={finish_reason!r}, usage={usage})"
            )
        try:
            parsed = strip_thinking_and_extract_json(text)
        except Exception as exc:
            if finish_reason == "length":
                raise RuntimeError(
                    f"Output truncated at max_tokens={mtok} "
                    f"(usage={usage}): {exc}"
                ) from exc
            raise
        return LLMResponse(
            data=parsed,
            raw_text=text,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=ms,
        )


# ---------------------------------------------------------------------------
# Prompt Templates (shared system prompts maximize vLLM --enable-prefix-caching)
# ---------------------------------------------------------------------------

PASS_B_SYSTEM_PROMPT = """You are an expert reading-coach curriculum designer building a Guided Reading Coach v5 lesson around a VERBATIM human-written reading passage.

ABSOLUTE SOURCE INTEGRITY & EXCERPT-BOUNDARY RULES:
- The reading passage was written by a human author and is LOCKED verbatim. Never alter, paraphrase, or modernize the passage text.
- EXCERPT-BOUNDARY RULE (STRICT): Base EVERY question, `core_idea`, `accept_ideas`, `confirm`, `miss_explanation`, and `two_choices` option EXCLUSIVELY on what is explicitly stated or directly implied inside the provided excerpt. NEVER import plot points, endings, or background facts from later in a famous book, story, or article that do not appear in the given text.

PEDAGOGY & SCHEMA RULES (STRICT):
- This is a TEACHING TOOL for middle- and high-school students (Grades 6-12), not a worksheet or test.
- Never use elementary/patronizing phrasing ("good job, buddy", "gold star", "kiddos", "!!").
- Use standard ASCII hyphens (`-`) and ordinary spaces in item text (never Unicode non-breaking hyphens `‑` or narrow no-break spaces).
- Produce EXACTLY 5 items with ids "q1", "q2", "q3", "q4", "q5", all with `"type": "short_answer"`. Never include `upgraded_from_cloze`.
- VARIED QUESTION STEMS (REQUIRED): Vary the phrasing, angle, and syntactic opening across Q1-Q5 so the lesson feels like a skilled teacher guiding a conversation—NEVER repeat the same boilerplate question template across items (for example, do not start Q1-Q4 all with "In Part X, what does the word '...' mean, and what detail tells you?").
- ANCHORED CRAFT STEMS (REQUIRED FOR `craft_and_perspective` / TONE / EFFECT ITEMS): Never write an open "guess-the-rubric-adjective" question (e.g., "What does X reveal about his tone?", "What effect does X have?", "How does X contribute to the overall tone?") when the rubric only accepts one specific tone/effect label and the passage excerpt could reasonably support another reading. Instead, NAME the target effect, tone, or contrast in the prompt and ask HOW the author's specific craft choice creates it (e.g., "How does contrasting his 'three-month pleasure excursion' with 'six or seven uncommonly long years' create a wry, ironic tone?"), and focus `core_idea`, `accept_ideas`, `key_concepts`, and `two_choices` on the craft mechanism rather than simply repeating the effect label already stated in the prompt.
- Progress `show_part` monotonically across the passage (e.g., part_1 -> part_2 -> part_3 -> all) with Q5 synthesizing across the full text (`show_part: "all"` or the final part).
- Every `target_clue` MUST be copied **character-for-character verbatim** from the passage text available up to `show_part`, preserving the author's exact punctuation and quotation marks (you may join two verbatim excerpts with ` ... `).
- Attempt-1 Non-Leakage:
  * `watch_for` guides the student's attention WITHOUT stating or summarizing `core_idea`.
  * Each `key_concepts[i].label` describes *what kind of evidence is missing* (e.g., "the second half of the explanation about traffic volume") WITHOUT leaking `core_idea` verbatim.
- Local Heuristic Rubric Precision:
  * `grading.core_idea` must be a concise, complete 1-2 sentence target answer.
  * `grading.accept_ideas` must contain 2-3 varied student paraphrases.
  * `grading.key_concepts` must have 1-2 groups (at least 2 if `require_both_parts: true`).
  * IMPORTANT: Put **concise 1-2 word student concept stems drawn from `core_idea` and `accept_ideas`** (NOT verbatim multi-word passage quotes or whole sentences!) in each `key_concepts[i].terms` list so `core_idea` and natural paraphrases match reliably while generic sentences and wrong `two_choices` options do NOT match as correct.
  * On multi-part and synthesis items (especially `q5`), set `require_both_parts: true` with 2 distinct `key_concepts` groups (e.g., the claim/cause AND the consequence/evidence/strategy) and avoid broad topic nouns that also appear in the wrong `two_choices` distractor.
  * `grading.true_off_target_examples` must include at least 1 real detail from that part of the passage that is true yet does not answer the specific question.
  * `grading.not_required` must list 1-2 full-phrase details not required (never single letters).
- Two-Choice Weigh-In (`two_choices`):
  * Options MUST be `[{"key": "A", "text": "..."}, {"key": "B", "text": "..."}]` with `correct_key` either `"A"` or `"B"`.
  * Mix `correct_key` across Q1-Q5 (never all A or all B).
  * Keep Option A and Option B roughly balanced in length (aim within 1.8x word count, strictly <= 2.2x) and make the wrong choice a genuinely plausible misreading grounded in the passage—never a cartoonish or obviously absurd opposite.

OUTPUT CONTRACT:
Note: Do NOT output `skill_guide` (it is supplied centrally by coach/skill_guides.json).
Return ONLY valid JSON with these exact top-level keys:
{
  "learning_goal": "<1 sentence>",
  "skill_frame": "<1 punchy sentence naming the skill and reading move>",
  "items": [ ... 5 items matching the exemplar schema ... ]
}
"""

JUDGE_SYSTEM_PROMPT = """You are a strict middle/high-school ELA curriculum editor auditing a newly built Guided Reading Coach v5 lesson anchored to a verbatim human-written passage.

Evaluate ONLY the coaching items and apparatus (never ask to edit the human author's passage):
1. register (1-5): Respectful middle/high-school tone? Zero grade-school infantilizing or wooden AI slop in the prompts/feedback?
2. skill_rigor (1-5): Do Q1-Q5 genuinely practice the declared reading skill with varied question stems (not repetitive boilerplate or shallow recall)?
3. distractors (1-5): Are the wrong `two_choices` options plausible misconceptions rather than obviously silly throwaways?
4. evidence_fit (1-5): Does each item stay strictly within the provided excerpt (zero outside plot spoilers or facts from later in a famous work), does `target_clue` truly justify `core_idea` and `accept_ideas` without logical leaps, and on tone/craft items does the prompt anchor the target effect (asking HOW the craft creates it) instead of forcing students to guess a single rubric tone adjective on an ambiguous line?

Pass only if EVERY score is >= 4. If any score <= 3, provide concise, actionable item-only fixes in `fix_list` referencing exact item IDs (e.g., "q3: distractor B is obviously absurd; replace with a plausible misreading of Part 2").

Return ONLY valid JSON:
{
  "pass": true | false,
  "scores": {"register": 1-5, "skill_rigor": 1-5, "distractors": 1-5, "evidence_fit": 1-5},
  "summary": "<1-2 sentence editorial verdict>",
  "fix_list": ["<concrete item-only fix if pass=false>"]
}
"""


def load_skill_exemplars(lessons_dir: Path = LESSONS_DIR) -> dict[str, dict[str, Any]]:
    """Load one golden exemplar lesson per canonical skill from lessons/."""
    exemplars: dict[str, dict[str, Any]] = {}
    for path in sorted(lessons_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        skill = data.get("meta", {}).get("skill")
        if skill in CANONICAL_SKILLS and skill not in exemplars:
            exemplars[skill] = data
    return exemplars


def _compact_exemplar_for_prompt(exemplar: dict[str, Any]) -> dict[str, Any]:
    """Provide a token-efficient 2-item slice of the golden exemplar to anchor JSON structure."""
    items = exemplar.get("items", [])
    raw_samples = [items[0], items[-1]] if len(items) >= 2 else items
    sample_items = [{k: v for k, v in it.items() if k != "upgraded_from_cloze"} for it in raw_samples]
    return {
        "learning_goal": exemplar["meta"]["learning_goal"],
        "skill_frame": exemplar["meta"]["skill_frame"],
        "sample_items_showing_exact_schema": sample_items,
    }


_UNICODE_HYPHENS_AND_SPACES = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen (frequently emitted by gpt-oss-120b)
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2212": "-",  # minus sign
        "\u00a0": " ",  # non-breaking space
        "\u202f": " ",  # narrow no-break space
        "\u2009": " ",  # thin space
        "\u2007": " ",  # figure space
    }
)


def _normalize_typography(text: str) -> str:
    """1-to-1 character normalization for verbatim clue matching (preserves string length)."""
    return (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .translate(_UNICODE_HYPHENS_AND_SPACES)
    )


def _sanitize_item_typography(value: Any, *, _skip_key: str | None = None) -> Any:
    """Fold Unicode non-breaking hyphens/spaces in LLM-authored item strings (never touches passage)."""
    if isinstance(value, str):
        return value.translate(_UNICODE_HYPHENS_AND_SPACES)
    if isinstance(value, list):
        return [_sanitize_item_typography(v) for v in value]
    if isinstance(value, dict):
        return {
            k: (v if k == _skip_key else _sanitize_item_typography(v))
            for k, v in value.items()
        }
    return value


def _find_verbatim_slice(segment: str, full_passage: str, norm_passage: str, norm_passage_lower: str) -> str | None:
    """Locate a single segment verbatim in full_passage (allowing 1-to-1 typography/case alignment)."""
    if segment in full_passage:
        return segment
    norm_seg = _normalize_typography(segment)
    idx = norm_passage.find(norm_seg)
    if idx != -1:
        return full_passage[idx : idx + len(norm_seg)]
    if len(norm_seg) >= 12:
        idx_ci = norm_passage_lower.find(norm_seg.lower())
        if idx_ci != -1:
            return full_passage[idx_ci : idx_ci + len(norm_seg)]
    return None


def _align_clue_to_verbatim_passage(clue: str, full_passage: str) -> str:
    """Align target_clue quoting/hyphens/spaces/sentence-skips to the UNALTERED human passage."""
    cleaned = clue.strip()
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"' and cleaned[1:-1] in full_passage:
        return cleaned[1:-1]
    if cleaned in full_passage:
        return cleaned

    # Map each segment back to exact character slices of the unmodified human passage.
    # If the model omitted an intervening sentence without writing ` ... `, split on
    # sentence boundaries ONLY when every constituent sentence is verbatim in full_passage.
    norm_passage = _normalize_typography(full_passage)
    norm_passage_lower = norm_passage.lower()
    segments = [seg.strip() for seg in cleaned.split("...") if seg.strip()]
    aligned_segments: list[str] = []
    for seg in segments:
        hit = _find_verbatim_slice(seg, full_passage, norm_passage, norm_passage_lower)
        if hit is not None:
            aligned_segments.append(hit)
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", seg) if s.strip()]
        if len(sentences) >= 2:
            sent_hits = [
                _find_verbatim_slice(s, full_passage, norm_passage, norm_passage_lower)
                for s in sentences
            ]
            if all(h is not None for h in sent_hits):
                aligned_segments.extend(h for h in sent_hits if h is not None)
                continue
        aligned_segments.append(seg)
    return " ... ".join(aligned_segments) if aligned_segments else cleaned


def _swap_choice_letter_refs(text: str) -> str:
    """Swap explicit Choice/Option/Answer A <-> B references in two_choices rationale copy."""
    return re.sub(
        r"\b(Choice|Option|Answer)\s+([AB])\b",
        lambda m: f"{m.group(1)} {'B' if m.group(2) == 'A' else 'A'}",
        text,
        flags=re.IGNORECASE,
    )


def _ensure_mixed_two_choices_keys(lesson: dict[str, Any]) -> None:
    """If all 5 items share one correct_key (all A or all B), deterministically flip items 2 and 4."""
    items = lesson.get("items", [])
    if not isinstance(items, list) or len(items) != 5:
        return
    valid_tcs: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return
        tc = item.get("two_choices")
        if not isinstance(tc, dict):
            return
        opts = tc.get("options")
        if (
            not isinstance(opts, list)
            or len(opts) != 2
            or [o.get("key") for o in opts if isinstance(o, dict)] != ["A", "B"]
            or tc.get("correct_key") not in ("A", "B")
        ):
            return
        valid_tcs.append(tc)

    if len({tc["correct_key"] for tc in valid_tcs}) > 1:
        return

    for idx in (1, 3):
        tc = valid_tcs[idx]
        opts = tc["options"]
        opts[0]["text"], opts[1]["text"] = opts[1]["text"], opts[0]["text"]
        tc["correct_key"] = "B" if tc["correct_key"] == "A" else "A"
        for field in ("why_right", "why_wrong"):
            if isinstance(tc.get(field), str):
                tc[field] = _swap_choice_letter_refs(tc[field])


def _tidy_verbatim_clues(lesson: dict[str, Any]) -> None:
    """Align item target_clue strings to the untouched human passage (NEVER edits lesson['passage'])."""
    passage = lesson.get("passage", {})
    if not isinstance(passage, dict):
        return
    ordered = sorted(
        passage.keys(),
        key=lambda k: (int(m.group(1)), k) if (m := re.match(r"^part_(\d+)$", k)) else (9999, k),
    )
    full_passage = "\n\n".join(passage[k] for k in ordered if isinstance(passage.get(k), str))

    for item in lesson.get("items", []):
        if not isinstance(item, dict):
            continue
        clue = item.get("target_clue")
        if not isinstance(clue, str) or not clue.strip():
            continue
        item["target_clue"] = _align_clue_to_verbatim_passage(clue, full_passage)


def build_pass_b_user_prompt(
    source: dict[str, Any],
    spec: BandLengthSpec,
    exemplar: dict[str, Any] | None,
) -> str:
    payload: dict[str, Any] = {
        "task": "Build learning_goal, skill_frame, and 5 progressive short_answer items (q1..q5) with VARIED question stems for this verbatim human-written passage.",
        "lesson_id": source["lesson_id"],
        "title": source["title"],
        "attribution": source["attribution"],
        "skill": source["skill"],
        "skill_name": CANONICAL_SKILLS[source["skill"]],
        "target_grade_band": spec.band,
        "skill_focus": source.get("skill_focus", ""),
        "passage": source["passage"],
    }
    if exemplar is not None:
        payload["golden_exemplar_for_schema_and_tone"] = _compact_exemplar_for_prompt(exemplar)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def assemble_v5_lesson(
    source: dict[str, Any],
    pass_b: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a v5 lesson preserving the human-written passage byte-for-byte."""
    skill = source["skill"]
    band = int(source["target_grade"])
    band_label = source.get("band_label", f"Band {band}.1")
    meta: dict[str, Any] = {
        "title": str(source["title"]).strip(),
        "skill": skill,
        "skill_name": CANONICAL_SKILLS[skill],
        "target_grade": band,
        "band_label": band_label,
        "learning_goal": _sanitize_item_typography(str(pass_b.get("learning_goal", "")).strip()),
        "skill_frame": _sanitize_item_typography(str(pass_b.get("skill_frame", "")).strip()),
        "attribution": str(source["attribution"]).strip(),
    }
    if source.get("source_url"):
        meta["source_url"] = str(source["source_url"]).strip()
    if source.get("license"):
        meta["license"] = str(source["license"]).strip()

    # Preserve verbatim human passage untouched; omit skill_guide unless explicitly overridden
    lesson: dict[str, Any] = {
        "schema_version": 5,
        "lesson_id": source["lesson_id"],
        "meta": meta,
        "passage": copy.deepcopy(source["passage"]),
        "items": [
            _sanitize_item_typography(
                {k: v for k, v in it.items() if k != "upgraded_from_cloze"},
                _skip_key="target_clue",
            )
            if isinstance(it, dict)
            else it
            for it in pass_b.get("items", [])
        ],
    }
    if isinstance(pass_b.get("skill_guide"), dict) and pass_b["skill_guide"]:
        lesson["skill_guide"] = pass_b["skill_guide"]

    _tidy_verbatim_clues(lesson)
    _ensure_mixed_two_choices_keys(lesson)
    if lesson["passage"] != source["passage"]:
        raise AssertionError("Verbatim integrity violation: human passage was modified during assembly!")
    return lesson


@dataclass
class LessonRunMetrics:
    lesson_id: str
    skill: str
    band: int
    status: str  # "passed" | "rejected_source" | "failed_pass_b" | "failed_judge" | "error"
    word_count: int = 0
    fk_grade: float = 0.0
    pass_b_attempts: int = 0
    judge_attempts: int = 0
    judge_pass: bool | None = None
    judge_scores: dict[str, Any] | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_sec: float = 0.0
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "lesson_id": self.lesson_id,
            "skill": self.skill,
            "band": self.band,
            "status": self.status,
            "word_count": self.word_count,
            "fk_grade": self.fk_grade,
            "pass_b_attempts": self.pass_b_attempts,
            "judge_attempts": self.judge_attempts,
            "judge_pass": self.judge_pass,
            "judge_scores": self.judge_scores,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "errors": list(self.errors),
        }


def generate_single_lesson(
    source: dict[str, Any],
    *,
    drafter: LLMClient,
    judge: LLMClient | None,
    exemplars: dict[str, dict[str, Any]],
    max_repairs: int = 2,
) -> tuple[dict[str, Any] | None, LessonRunMetrics]:
    """Screen verbatim human source -> Pass B (+item repair) -> optional Stage 3 Judge (+1 item polish)."""
    t0 = time.perf_counter()
    lesson_id = source["lesson_id"]
    skill = source["skill"]
    band = int(source["target_grade"])
    spec = BAND_WORD_TARGETS[band]
    original_passage = copy.deepcopy(source.get("passage", {}))

    metrics = LessonRunMetrics(lesson_id=lesson_id, skill=skill, band=band, status="error")

    try:
        # ---- STAGE 1: Deterministic Human-Source Screening (Keep or Reject — NEVER alter text) ----
        src_errors, _, readability = validate_source_passage(
            original_passage,
            band,
            attribution=str(source.get("attribution", "")),
            check_human_source=True,
        )
        if not str(source.get("title", "")).strip():
            src_errors.append("Missing non-empty source title")
        metrics.word_count = int(readability["words"])
        metrics.fk_grade = float(readability["fk_grade"])

        if src_errors:
            metrics.status = "rejected_source"
            metrics.errors = tuple(src_errors)
            metrics.elapsed_sec = time.perf_counter() - t0
            return None, metrics

        # ---- STAGE 2 (PASS B ONLY): Build 5 coaching items for the verbatim human passage ----
        exemplar = exemplars.get(skill)
        pass_b_user = build_pass_b_user_prompt(source, spec, exemplar)
        pass_b_data: dict[str, Any] = {}
        lesson: dict[str, Any] = {}
        report: ValidationReport | None = None

        for attempt in range(1, max_repairs + 2):
            metrics.pass_b_attempts = attempt
            prompt_text = pass_b_user if attempt == 1 else json.dumps(
                {
                    "task": "Fix EVERY Stage 2 validation error in the v5 coaching items below. NEVER alter the human passage; ensure every target_clue is a verbatim substring of the passage and Q1-Q5 have varied question stems.",
                    "passage": original_passage,
                    "previous_pass_b": pass_b_data,
                    "validator_errors_to_fix": list(report.errors) if report else [],
                },
                indent=2,
                ensure_ascii=False,
            )
            resp = drafter.call_json(
                PASS_B_SYSTEM_PROMPT,
                prompt_text,
                temperature=0.35 if attempt == 1 else 0.15,
                max_tokens=9500,
                mock_context={
                    "stage": "pass_b",
                    "source": source,
                    "spec": spec,
                    "attempt": attempt,
                },
            )
            metrics.tokens_in += resp.tokens_in
            metrics.tokens_out += resp.tokens_out
            pass_b_data = resp.data
            lesson = assemble_v5_lesson(source, pass_b_data)
            report = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
            if report.ok:
                break

        assert report is not None
        metrics.word_count = report.word_count
        metrics.fk_grade = report.fk_grade

        if not report.ok:
            metrics.status = "failed_pass_b"
            metrics.errors = report.errors
            metrics.elapsed_sec = time.perf_counter() - t0
            return lesson, metrics

        # ---- STAGE 3: Optional Independent Compliance Judge (items only) ----
        if judge is not None:
            for j_attempt in (1, 2):
                metrics.judge_attempts = j_attempt
                j_resp = judge.call_json(
                    JUDGE_SYSTEM_PROMPT,
                    json.dumps(lesson, ensure_ascii=False),
                    temperature=0.1,
                    max_tokens=2048,
                    mock_context={"stage": "judge", "lesson": lesson, "attempt": j_attempt},
                )
                metrics.tokens_in += j_resp.tokens_in
                metrics.tokens_out += j_resp.tokens_out
                j_data = j_resp.data
                j_pass = bool(j_data.get("pass", False))
                metrics.judge_pass = j_pass
                metrics.judge_scores = j_data.get("scores")
                fix_list = j_data.get("fix_list") or []

                if j_pass:
                    break
                if j_attempt == 2 or not fix_list:
                    metrics.status = "failed_judge"
                    metrics.errors = tuple(str(x) for x in fix_list) or (str(j_data.get("summary", "Judge rejected")),)
                    metrics.elapsed_sec = time.perf_counter() - t0
                    return lesson, metrics

                polish_prompt = json.dumps(
                    {
                        "task": "Apply ONLY the editorial item fixes listed below while preserving strict v5 schema, varied Q1-Q5 stems, and verbatim target_clue strings. Do NOT alter the human passage.",
                        "passage": original_passage,
                        "current_pass_b": pass_b_data,
                        "editorial_fix_list": fix_list,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                p_resp = drafter.call_json(
                    PASS_B_SYSTEM_PROMPT,
                    polish_prompt,
                    temperature=0.2,
                    max_tokens=9500,
                    mock_context={
                        "stage": "pass_b",
                        "source": source,
                        "spec": spec,
                        "attempt": metrics.pass_b_attempts + 1,
                    },
                )
                metrics.pass_b_attempts += 1
                metrics.tokens_in += p_resp.tokens_in
                metrics.tokens_out += p_resp.tokens_out
                pass_b_data = p_resp.data
                lesson = assemble_v5_lesson(source, pass_b_data)
                re_report = validate_v5_lesson(lesson, strict_length=True, strict_quality=True)
                if not re_report.ok:
                    metrics.status = "failed_pass_b"
                    metrics.errors = re_report.errors
                    metrics.elapsed_sec = time.perf_counter() - t0
                    return lesson, metrics

        assert lesson["passage"] == original_passage, "Human passage must remain verbatim"
        metrics.status = "passed"
        metrics.elapsed_sec = time.perf_counter() - t0
        return lesson, metrics

    except Exception as exc:
        metrics.status = "error"
        metrics.errors = (f"{type(exc).__name__}: {exc}",)
        metrics.elapsed_sec = time.perf_counter() - t0
        return None, metrics


# ---------------------------------------------------------------------------
# Offline Deterministic Mock Pass B Generator ($0 pipeline & repair dry runs)
# ---------------------------------------------------------------------------

def _extract_verbatim_sentence(text: str, index: int = 0) -> str:
    """Return a clean verbatim sentence from a human passage part without altering a character."""
    # Split on sentence-ending punctuation followed by whitespace
    spans = list(re.finditer(r"[^.!?]+[.!?](?:['\"\u201d\u2019])?", text))
    candidates = [m.group(0).strip() for m in spans if count_words(m.group(0)) >= 6]
    if not candidates:
        return text.strip()
    return candidates[min(index, len(candidates) - 1)]


def _extract_distinct_keywords(text: str, limit: int = 4) -> list[str]:
    stop = {
        "about", "after", "again", "against", "because", "before", "being", "between",
        "could", "during", "every", "first", "found", "great", "having", "however",
        "might", "never", "other", "people", "should", "since", "still", "their",
        "there", "these", "thing", "think", "those", "through", "under", "until",
        "where", "which", "while", "without", "would", "author", "paragraph", "detail",
        "details", "interesting", "several", "topic", "wrote", "passage",
    }
    words = re.findall(r"[A-Za-z]{5,}", text)
    seen: list[str] = []
    for w in words:
        lw = w.lower()
        if lw not in stop and lw not in seen:
            seen.append(lw)
        if len(seen) >= limit:
            break
    return seen or ["evidence", "passage"]


def _mock_generate(ctx: dict[str, Any]) -> dict[str, Any]:
    stage = ctx.get("stage", "")
    if stage == "judge":
        return {
            "pass": True,
            "scores": {"register": 5, "skill_rigor": 4, "distractors": 4, "evidence_fit": 5},
            "summary": "Mock compliance pass on verbatim human passage.",
            "fix_list": [],
        }

    if stage == "pass_b":
        source = ctx["source"]
        spec: BandLengthSpec = ctx["spec"]
        band = spec.band
        skill = source["skill"]
        passage: dict[str, str] = source["passage"]
        part_keys = sorted(passage.keys(), key=lambda k: int(k.split("_")[1]))

        show_plan = [
            part_keys[0],
            part_keys[min(1, len(part_keys) - 1)],
            part_keys[min(2, len(part_keys) - 1)],
            part_keys[-1],
            "all",
        ]
        correct_keys = ["A", "B", "A", "B", "A"]
        varied_prompts = [
            "What concrete fact does the opening section establish right away?",
            "Why does the key shift in the next section matter for the author's point?",
            "How does the specific detail in this section deepen the reader's understanding?",
            "What conclusion does the closing evidence point toward?",
            "Putting the full passage together, what overarching pattern connects the beginning and the end?",
        ]
        watch_fors = [
            "Focus on the exact opening observation rather than background scenery.",
            "Trace the specific action or change introduced in the second section.",
            "Look closely at the concrete wording the author chooses here.",
            "Check how the final section's evidence builds on what came earlier.",
            "Connect the opening premise in Part 1 with the closing takeaway.",
        ]

        items: list[dict[str, Any]] = []
        for idx in range(5):
            pk = show_plan[idx]
            source_part = part_keys[0] if pk == "all" else pk
            clue = _extract_verbatim_sentence(passage[source_part], index=0 if idx < 4 else 1)
            kws = _extract_distinct_keywords(clue, limit=4)
            k1 = kws[0]
            k2 = kws[1] if len(kws) > 1 else kws[0]

            core_idea = f"The text directly highlights {k1} and {k2} as the central point of this section."
            accepts = [
                f"It shows how {k1} connects directly to {k2} in the passage.",
                f"The author emphasizes {k1} alongside {k2} here.",
            ]
            right_txt = f"The author emphasizes {k1} and {k2} to establish this section's main point."
            wrong_txt = "The author abandons the main subject and inserts an unrelated fictional anecdote instead."

            ck = correct_keys[idx]
            opt_a = right_txt if ck == "A" else wrong_txt
            opt_b = wrong_txt if ck == "A" else right_txt
            items.append(
                {
                    "id": f"q{idx + 1}",
                    "type": "short_answer",
                    "show_part": pk,
                    "prompt": varied_prompts[idx],
                    "watch_for": watch_fors[idx],
                    "target_clue": clue,
                    "coaching_guidance": "Accept clear paraphrases grounded in the verbatim clue; redirect off-target facts back to the specific question.",
                    "grading": {
                        "core_idea": core_idea,
                        "accept_ideas": accepts,
                        "require_both_parts": False,
                        "key_concepts": [
                            {
                                "label": "the core textual detail from this section",
                                "terms": kws[:3],
                            }
                        ],
                        "true_off_target_examples": [
                            {
                                "terms": ["background", "earlier", "opening"],
                                "note": "that detail appears in the text, but it does not directly answer this question",
                            }
                        ],
                        "not_required": ["Exact publication dates or side historical trivia"],
                        "confirm": f"Solid catch. {core_idea}",
                        "miss_explanation": f"Look back at the target sentence: {core_idea}",
                    },
                    "two_choices": {
                        "prompt": "Weigh these two readings — which one fits the text evidence?",
                        "options": [
                            {"key": "A", "text": opt_a},
                            {"key": "B", "text": opt_b},
                        ],
                        "correct_key": ck,
                        "why_right": f"Choice {ck} stays anchored to the exact evidence in the passage.",
                        "why_wrong": f"The other choice is not supported by the passage; Choice {ck} matches the text.",
                    },
                }
            )

        return {
            "learning_goal": f"Apply {CANONICAL_SKILLS[skill]} to a verbatim Band {band} passage using direct textual evidence.",
            "skill_frame": f"Today's skill — {CANONICAL_SKILLS[skill]}: anchor every claim in exact lines from the author's text.",
            "items": items,
        }

    raise ValueError(f"Unknown mock stage: {stage!r}")


# ---------------------------------------------------------------------------
# Screening + Batch Runner + Checkpointing + Summary Report
# ---------------------------------------------------------------------------

def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("sources")
    if entries is None:
        entries = manifest.get("seeds", [])
    return list(entries)


def screen_sources(seeds_path: Path, *, limit: int | None = None) -> dict[str, Any]:
    """Deterministically screen a human-source manifest at $0 (no LLM calls)."""
    sources = _load_manifest_entries(seeds_path)
    if limit is not None:
        sources = sources[:limit]

    passed = 0
    rejected = 0
    print(f"Screening {len(sources)} human-written source(s) from {seeds_path} ($0 deterministic gate):")
    for src in sources:
        lid = src.get("lesson_id", "<missing>")
        band = int(src.get("target_grade", 0))
        skill = src.get("skill", "?")
        errs, _, r = validate_source_passage(
            src.get("passage", {}),
            band,
            attribution=str(src.get("attribution", "")),
            check_human_source=True,
        )
        if not str(src.get("title", "")).strip():
            errs.append("Missing non-empty source title")
        tag = "OK  " if not errs else "REJ "
        if not errs:
            passed += 1
        else:
            rejected += 1
        print(
            f"  [{tag}] {lid:<34} skill={skill:<21} B{band:>2} "
            f"{int(r['words']):>4}w FK{r['fk_grade']:>4.1f} parts={len(src.get('passage', {}))}"
        )
        for e in errs:
            print(f"         REASON: {e}")

    print(f"\nScreening summary: {passed} accepted / {rejected} rejected (human passages never altered).")
    return {"total": len(sources), "passed": passed, "rejected": rejected}


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_batch(
    *,
    seeds_path: Path,
    out_dir: Path,
    drafter: LLMClient,
    judge: LLMClient | None,
    max_repairs: int = 2,
    concurrency: int = 1,
    resume: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    sources = _load_manifest_entries(seeds_path)
    if limit is not None:
        sources = sources[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    failed_dir = out_dir / "failed"
    report_path = out_dir / "run_report.jsonl"
    exemplars = load_skill_exemplars()

    todo: list[dict[str, Any]] = []
    skipped = 0
    for src in sources:
        target_file = out_dir / f"{src['lesson_id']}.json"
        if resume and target_file.exists():
            skipped += 1
            continue
        todo.append(src)

    print(
        f"Factory starting (Human-Text-Only Pass B): {len(todo)} to generate ({skipped} already checkpointed) | "
        f"drafter={drafter.backend}:{drafter.model} | "
        f"judge={f'{judge.backend}:{judge.model}' if judge else 'none'} | "
        f"concurrency={concurrency}"
    )

    lock = threading.Lock()
    results: list[LessonRunMetrics] = []
    completed_count = 0

    def _worker(src: dict[str, Any]) -> LessonRunMetrics:
        nonlocal completed_count
        lesson, m = generate_single_lesson(
            src,
            drafter=drafter,
            judge=judge,
            exemplars=exemplars,
            max_repairs=max_repairs,
        )
        with lock:
            completed_count += 1
            if m.status == "passed" and lesson is not None:
                _atomic_write_json(out_dir / f"{m.lesson_id}.json", lesson)
            else:
                _atomic_write_json(
                    failed_dir / f"{m.lesson_id}.json",
                    {"metrics": m.to_dict(), "draft": lesson},
                )
            with report_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")

            tag = "PASS" if m.status == "passed" else ("REJ " if m.status == "rejected_source" else "FAIL")
            extra = f" | {m.errors[0][:75]}" if m.errors else ""
            print(
                f"  [{completed_count:>2}/{len(todo)}] [{tag}] {m.lesson_id:<34} "
                f"B{m.band:>2} {m.word_count:>4}w FK{m.fk_grade:>4.1f} "
                f"B={m.pass_b_attempts} J={m.judge_attempts} "
                f"({m.elapsed_sec:.1f}s){extra}",
                flush=True,
            )
        return m

    t_batch = time.perf_counter()
    if concurrency <= 1:
        for src in todo:
            results.append(_worker(src))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_worker, src) for src in todo]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

    total_elapsed = time.perf_counter() - t_batch
    passed = [r for r in results if r.status == "passed"]
    failed = [r for r in results if r.status != "passed"]
    first_pass_clean = sum(1 for r in passed if r.pass_b_attempts == 1)
    tot_in = sum(r.tokens_in for r in results)
    tot_out = sum(r.tokens_out for r in results)

    summary = {
        "total_attempted": len(results),
        "skipped_existing": skipped,
        "passed": len(passed),
        "failed": len(failed),
        "first_pass_clean": first_pass_clean,
        "tokens_in": tot_in,
        "tokens_out": tot_out,
        "elapsed_sec": round(total_elapsed, 2),
        "failure_breakdown": {
            st: sum(1 for r in failed if r.status == st)
            for st in sorted({r.status for r in failed})
        },
        "out_dir": str(out_dir),
    }

    print("\n=== Batch Summary ===")
    print(
        f"Passed: {summary['passed']}/{summary['total_attempted']} "
        f"(first-pass clean: {first_pass_clean}, skipped existing: {skipped}) | "
        f"Tokens: {tot_in:,} in / {tot_out:,} out | Wall time: {total_elapsed:.1f}s"
    )
    if failed:
        print(f"Failed/rejected records saved in: {failed_dir}")
        for st, cnt in summary["failure_breakdown"].items():
            print(f"  - {st}: {cnt}")
    if "runpod" in drafter.base_url.lower():
        print("\n*** REMINDER: Terminate your Runpod pod now so idle GPU/disk hours do not drain your balance! ***")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Guided Reading Coach v5 Lesson Factory (Human-Text-Only Pass B)")
    ap.add_argument("--print-runpod-guide", action="store_true", help="Print click-by-click Runpod vLLM setup guide and exit")
    ap.add_argument("--screen-only", action="store_true", help="Run $0 deterministic source screening on --seeds and exit")
    ap.add_argument("--check", action="store_true", help="Run a quick health check against the configured drafter/judge")
    ap.add_argument("--seeds", type=Path, default=DEFAULT_SOURCES_PATH, help="Human-source passage manifest JSON")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "staging" / "pilot_runpod", help="Output directory for generated lessons")
    ap.add_argument("--backend", default="mock", choices=("mock", "openai-compat", "gemini", "xai"), help="Pass B LLM backend")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible base URL (e.g. https://<pod>-8000.proxy.runpod.net/v1)")
    ap.add_argument("--model", default="", help="Pass B model name (e.g. openai/gpt-oss-120b or gemini-2.5-flash)")
    ap.add_argument("--api-key", default="", help="Optional API key (defaults to env vars)")
    ap.add_argument("--judge-backend", default="none", choices=("none", "mock", "openai-compat", "gemini", "xai"), help="Optional Stage 3 compliance judge backend")
    ap.add_argument("--judge-base-url", default="", help="Optional base URL for Stage 3 judge")
    ap.add_argument("--judge-model", default="", help="Optional model name for Stage 3 judge")
    ap.add_argument("--max-repairs", type=int, default=2, help="Max local deterministic repair retries on Pass B items")
    ap.add_argument("--concurrency", type=int, default=1, help="Parallel lesson workers (use 4 on Runpod vLLM)")
    ap.add_argument("--resume", action="store_true", help="Skip lessons already written in --out-dir")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N human sources")
    args = ap.parse_args()

    if args.print_runpod_guide:
        print(RUNPOD_SETUP_GUIDE)
        return

    if args.screen_only:
        res = screen_sources(args.seeds, limit=args.limit)
        raise SystemExit(0 if res["rejected"] == 0 else 1)

    drafter = LLMClient(
        args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    judge = (
        LLMClient(
            args.judge_backend,
            model=args.judge_model,
            base_url=args.judge_base_url,
            temperature=0.1,
            max_tokens=2048,
        )
        if args.judge_backend != "none"
        else None
    )

    if args.check:
        ok, msg = drafter.health_check()
        print(f"Drafter check: [{'OK' if ok else 'FAIL'}] {msg}")
        j_ok = True
        if judge is not None:
            j_ok, j_msg = judge.health_check()
            print(f"Judge check  : [{'OK' if j_ok else 'FAIL'}] {j_msg}")
        raise SystemExit(0 if (ok and j_ok) else 1)

    summary = run_batch(
        seeds_path=args.seeds,
        out_dir=args.out_dir,
        drafter=drafter,
        judge=judge,
        max_repairs=args.max_repairs,
        concurrency=args.concurrency,
        resume=args.resume,
        limit=args.limit,
    )
    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
