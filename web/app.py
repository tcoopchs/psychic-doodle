"""Production FastAPI ASGI server for Guided Reading Coach (v2).

Run locally:
    uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload

Run in production (Linux systemd):
    gunicorn web.app:app -k uvicorn.workers.UvicornWorker --workers 2 --bind 127.0.0.1:8000

Zero database, zero PII:
- All lessons load from local disk (`LESSONS_DIR`, default `<repo>/lessons`).
- Session state, exit tickets, teacher launch links, and teacher auth cookies are
  stateless HMAC-SHA256 signed tokens using `SESSION_SECRET`.
- Selectable coach backends via `.env` (`GRADER_BACKEND`):
  xai | gemini | openrouter | local-llm | local | auto.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from coach.catalog import CatalogEntry, LessonCatalog, default_lessons_dir
from coach.engine import LessonEngine, TokenSigner
from coach.grader import (
    ALL_BACKENDS,
    SELECTABLE_BACKENDS,
    SemanticGrader,
    list_configured_backends,
    load_dotenv,
)
from coach.progression import (
    DEFAULT_CARRY,
    SKILL_VECTOR_ORDER,
    CarryState,
    LessonOutcome,
    evaluate_progression,
    skill_vector_to_dict,
)
from coach.schema import CANONICAL_SKILLS

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BODY_BYTES = 32768
TEACHER_COOKIE_NAME = "pd_teacher"
DEFAULT_DEV_SECRET = "dev-local-secret-change-me"
DEFAULT_DEV_PIN = "1234"
DEFAULT_LAUNCH_TTL_DAYS = 7
SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

FLAG_DESCRIPTIONS: dict[str, str] = {
    "stopped_incomplete": "Lesson stopped early; progression window unchanged.",
    "copy_paste_habit": "Repeated passage copy-pasting detected; check in on paraphrasing in own words.",
    "recognition_vs_writing_gap": "Missed open-response questions but succeeded on A/B weigh-ins across 2 lessons (writing/expression gap).",
    "daily_move_cap_deferred": "Earned a band move, deferred until tomorrow (max 1 band move per day).",
    "at_top_band": "Earned Clear criteria while already at the top band.",
    "at_bottom_band": "Triggered Frustration criteria while already at the Band 4 floor.",
    "teacher_hold_two_downs": "HOLD (2d): 2 consecutive downward band moves — teacher check-in required before resuming.",
    "teacher_hold_rung_exhausted": "HOLD (rx): Completed all lessons in this band's rung without moving — teacher check-in required.",
    "rung_1_complete": "Completed Rung 1 (6 lessons in this band); continuing into Rung 2.",
    "needs_second_skill_clear": "Cleared 1 distinct skill at this band; requires a 2nd distinct skill clear before moving up.",
}


def _describe_flag(code: str) -> str:
    if code in FLAG_DESCRIPTIONS:
        return FLAG_DESCRIPTIONS[code]
    if code.startswith("skill_bottleneck:"):
        sk = code.split(":", 1)[1]
        sk_name = CANONICAL_SKILLS.get(sk, sk)
        return (
            f"Isolated struggle in {sk_name} while clearing other skills at this band — "
            f"staying at the same band for targeted {sk_name} practice."
        )
    return code


def _build_class_triage(decoded: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a 5-second stateless classroom triage rollup from a batch of decoded exit tickets."""
    valid_items = [d for d in decoded if d.get("valid")]
    invalid_count = len(decoded) - len(valid_items)

    decisions = {"UP": 0, "STAY": 0, "DOWN": 0, "HOLD": 0}
    buckets = {"1": 0, "m": 0, "0": 0, "incomplete": 0}
    skill_stats: dict[str, dict[str, Any]] = {}
    flag_counts: dict[str, int] = {}
    filter_counts = {
        "all": len(valid_items),
        "held": 0,
        "frustration": 0,
        "writing_gap": 0,
        "copy_paste": 0,
        "bottleneck": 0,
        "clear": 0,
    }

    for item in valid_items:
        prog = item["progression"]
        acc = item["accounting"]
        lesson = item["completed_lesson"]

        dec = str(prog.get("decision") or "STAY")
        if dec in decisions:
            decisions[dec] += 1

        b = prog.get("bucket")
        if b in ("1", "m", "0"):
            buckets[b] += 1
        else:
            buckets["incomplete"] += 1

        flags = list(prog.get("flags") or [])
        for f in flags:
            flag_counts[f] = flag_counts.get(f, 0) + 1

        is_held = bool(prog.get("held"))
        is_writing_gap = (
            "recognition_vs_writing_gap" in flags
            or (int(acc.get("x", 0)) >= 2 and int(acc.get("wc", 0)) >= 2)
        )
        is_copy_paste = "copy_paste_habit" in flags or int(acc.get("yc", 0)) >= 2
        is_bottleneck = any(f.startswith("skill_bottleneck:") for f in flags)

        if is_held:
            filter_counts["held"] += 1
        if b == "0":
            filter_counts["frustration"] += 1
        if b == "1":
            filter_counts["clear"] += 1
        if is_writing_gap:
            filter_counts["writing_gap"] += 1
        if is_copy_paste:
            filter_counts["copy_paste"] += 1
        if is_bottleneck:
            filter_counts["bottleneck"] += 1

        sk = str(lesson.get("skill") or "unknown")
        sk_name = str(lesson.get("skill_name") or CANONICAL_SKILLS.get(sk, sk))
        st = skill_stats.setdefault(
            sk,
            {
                "skill": sk,
                "skill_name": sk_name,
                "total": 0,
                "clear": 0,
                "instructional": 0,
                "frustration": 0,
                "incomplete": 0,
                "_u_sum": 0,
            },
        )
        st["total"] += 1
        st["_u_sum"] += int(acc.get("u", 0))
        if b == "1":
            st["clear"] += 1
        elif b == "m":
            st["instructional"] += 1
        elif b == "0":
            st["frustration"] += 1
        else:
            st["incomplete"] += 1

    by_skill: list[dict[str, Any]] = []
    for st in skill_stats.values():
        avg_u = round(st["_u_sum"] / st["total"], 1) if st["total"] else 0.0
        by_skill.append({
            "skill": st["skill"],
            "skill_name": st["skill_name"],
            "total": st["total"],
            "clear": st["clear"],
            "instructional": st["instructional"],
            "frustration": st["frustration"],
            "incomplete": st["incomplete"],
            "avg_unaided": avg_u,
        })
    by_skill.sort(key=lambda r: (-r["frustration"], r["avg_unaided"], -r["total"], r["skill_name"]))

    sorted_flags = [
        {"code": code, "count": cnt, "description": _describe_flag(code)}
        for code, cnt in sorted(flag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Concise 1-sentence deterministic mini-lesson recommendation
    mini_lesson_hint = ""
    if valid_items:
        top_frust = next((s for s in by_skill if s["frustration"] > 0), None)
        if filter_counts["held"] >= 2:
            mini_lesson_hint = (
                f"{filter_counts['held']} students have active teacher holds — filter to Held first to run quick 1-on-1 check-ins and hand out resume links."
            )
        elif top_frust and (top_frust["frustration"] >= 2 or (top_frust["frustration"] / max(1, top_frust["total"])) >= 0.4):
            mini_lesson_hint = (
                f"Top class focus: {top_frust['skill_name']} had {top_frust['frustration']}/{top_frust['total']} frustration tickets "
                f"(avg {top_frust['avg_unaided']}/5 unaided) — consider a 5-minute mini-lesson before tomorrow's reading."
            )
        elif filter_counts["writing_gap"] >= 2:
            mini_lesson_hint = (
                f"{filter_counts['writing_gap']} students show a recognition-vs-writing gap (missed open tries but caught A/B weigh-ins) — "
                "model turning a highlighted line into a 1-sentence paraphrase together."
            )
        elif filter_counts["copy_paste"] >= 2:
            mini_lesson_hint = (
                f"{filter_counts['copy_paste']} students triggered copy-paste warnings — run a quick 2-minute 'read, look away, say it in your own words' warm-up."
            )
        elif buckets["1"] >= max(1, len(valid_items) // 2):
            mini_lesson_hint = (
                f"Strong class momentum: {buckets['1']}/{len(valid_items)} tickets earned Clear (4–5/5 unaided)."
            )
        else:
            mini_lesson_hint = (
                f"Productive stretch across the group ({buckets['1']} Clear · {buckets['m']} Instructional · {buckets['0']} Frustration) — check individual cards below for targeted nudges."
            )

    return {
        "total_tickets": len(decoded),
        "valid_count": len(valid_items),
        "invalid_count": invalid_count,
        "decisions": decisions,
        "buckets": buckets,
        "by_skill": by_skill,
        "flag_counts": sorted_flags,
        "filter_counts": filter_counts,
        "mini_lesson_hint": mini_lesson_hint,
    }


class _RateLimiter:
    """Thread-safe in-memory sliding-window rate limiter per client IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def allow(self, bucket: str, client_ip: str, *, limit: int, window_sec: float) -> bool:
        now = time.monotonic()
        cutoff = now - window_sec
        key = (bucket, client_ip)
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit:
                return False
            dq.append(now)
            return True


@dataclass
class AppRuntime:
    app_env: str
    show_inspector: bool
    cookie_secure: str  # "auto" | "true" | "false"
    tz: Any
    catalog: LessonCatalog
    signer: TokenSigner
    teacher_pin: str
    grader: SemanticGrader
    http_client: httpx.Client
    rate_limiter: _RateLimiter
    grader_lock: threading.Lock


def _resolve_timezone(tz_name: str | None = None):
    name = (tz_name if tz_name is not None else os.environ.get("APP_TIMEZONE", "")).strip()
    if name:
        return ZoneInfo(name)
    return datetime.now().astimezone().tzinfo


def _local_now(rt: AppRuntime, now_ts: int | None = None) -> datetime:
    if now_ts is None:
        return datetime.now(rt.tz)
    return datetime.fromtimestamp(int(now_ts), tz=rt.tz)


def _initial_carry_for_entry(catalog: LessonCatalog, entry: CatalogEntry) -> str:
    rung_len = catalog.rung_length_for_band(entry.target_grade)
    seq = entry.rung_seq if entry.rung_seq is not None else 1
    seq = max(1, min(rung_len, seq))
    return CarryState(seq=seq, max_seq=rung_len).serialize()


def _is_cookie_secure(request: Request, rt: AppRuntime) -> bool:
    if rt.cookie_secure == "true":
        return True
    if rt.cookie_secure == "false":
        return False
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if forwarded_proto:
        return forwarded_proto == "https"
    return request.url.scheme == "https"


def _make_pooled_http_post(client: httpx.Client):
    def _post(url: str, headers: dict[str, str], body: dict[str, Any], timeout: int = 25) -> dict[str, Any]:
        merged_headers = {"User-Agent": "psychic-doodle-server/2.0", **headers}
        try:
            resp = client.post(url, headers=merged_headers, json=body, timeout=float(timeout))
        except httpx.HTTPError as exc:
            raise ValueError(f"HTTP transport error: {exc}") from exc
        if resp.status_code >= 400:
            raise ValueError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()

    return _post


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _extract_band_fallback(lesson_id: str, default_band: int = 6) -> int:
    m = re.search(r"_band_(\d+)_", lesson_id)
    if m:
        return max(4, min(12, int(m.group(1))))
    return default_band


def _backend_missing_env_hint(backend: str) -> str | None:
    if backend == "xai" and not (os.environ.get("XAI_API_KEY") or os.environ.get("XAI_KEY")):
        return "XAI_API_KEY is not set in .env"
    if backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        return "GEMINI_API_KEY is not set in .env"
    if backend == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        return "OPENROUTER_API_KEY is not set in .env"
    if backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        return "OPENAI_API_KEY is not set in .env"
    if backend == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
        return "DEEPSEEK_API_KEY is not set in .env"
    if backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        return "ANTHROPIC_API_KEY is not set in .env"
    return None


def _build_route_payload(
    rt: AppRuntime,
    ticket: str,
    *,
    today: date | str | None = None,
    now_ts: int | None = None,
) -> dict[str, Any]:
    fields = rt.signer.verify_ticket(ticket.strip())
    outcome = LessonOutcome.from_ticket_fields(fields)

    now_dt = _local_now(rt, now_ts=now_ts)
    if today is None:
        current_day = now_dt.date()
    elif isinstance(today, date):
        current_day = today
    else:
        raw_day = str(today).strip().replace("-", "")
        current_day = date(int(raw_day[:4]), int(raw_day[4:6]), int(raw_day[6:8]))

    completed_entry: CatalogEntry | None = None
    try:
        completed_entry = rt.catalog.get_entry(outcome.lesson_id)
        current_band = completed_entry.target_grade
    except KeyError:
        current_band = _extract_band_fallback(outcome.lesson_id, default_band=rt.catalog.min_band)

    rung_length = rt.catalog.rung_length_for_band(current_band)
    carry_before = CarryState.parse(outcome.carry, max_seq=rung_length)
    carry_override: CarryState | None = None
    if (
        completed_entry is not None
        and completed_entry.rung_seq is not None
        and carry_before.seq < completed_entry.rung_seq
    ):
        synced_seq = min(rung_length, completed_entry.rung_seq)
        carry_override = CarryState(
            seq=synced_seq,
            window=carry_before.window,
            downs=carry_before.downs,
            m_streak=carry_before.m_streak,
            wc_streak=carry_before.wc_streak,
            yc_streak=carry_before.yc_streak,
            last_move_day=carry_before.last_move_day,
            hold=carry_before.hold,
            skills=carry_before.skills,
            max_seq=rung_length,
        )

    prog = evaluate_progression(
        outcome,
        current_band=current_band,
        min_band=rt.catalog.min_band,
        max_band=rt.catalog.max_band,
        rung_length=rung_length,
        today=current_day,
        carry_override=carry_override,
        skill=completed_entry.skill if completed_entry else None,
    )

    if prog.decision in ("UP", "DOWN") or prog.held:
        next_entry = rt.catalog.lesson_for_slot(prog.next_band, prog.next_seq)
    else:
        next_entry = rt.catalog.next_lesson_for_carry(
            band=prog.next_band,
            seq=prog.next_seq,
            skills=prog.next_carry.skills,
            preferred_skill=prog.recommended_skill,
            completed_lesson_id=outcome.lesson_id,
            completed_seq=completed_entry.rung_seq if completed_entry else None,
        )

    completed_at_raw = fields.get("completed_at")
    completed_at: int | None = int(completed_at_raw) if completed_at_raw is not None else None
    completed_dt = datetime.fromtimestamp(completed_at, tz=rt.tz) if completed_at is not None else None
    completed_date = completed_dt.date() if completed_dt is not None else None
    unlock_date = (completed_date + timedelta(days=1)) if completed_date is not None else None

    incomplete_ticket = bool(outcome.stopped or outcome.done < outcome.expected_items)
    missing_timestamp = completed_date is None
    cooldown_active = False
    if incomplete_ticket:
        unlock_status = "incomplete"
    elif prog.held:
        unlock_status = "held"
    elif missing_timestamp:
        unlock_status = "missing_timestamp"
    elif unlock_date is not None and current_day < unlock_date:
        cooldown_active = True
        unlock_status = "cooldown"
    else:
        unlock_status = "ready"

    next_launch_token: str | None = None
    if unlock_status == "ready":
        next_launch_token = rt.signer.sign_launch(
            {
                "lesson_id": next_entry.lesson_id,
                "carry": prog.next_carry_str,
                "lock_lesson": False,
            },
            ttl_seconds=DEFAULT_LAUNCH_TTL_DAYS * 86400,
        )

    return {
        "valid": True,
        "fields": fields,
        "accounting": {
            "done": outcome.done,
            "u": outcome.u,
            "g": outcome.g,
            "x": outcome.x,
            "wc": outcome.wc,
            "yc": outcome.yc,
            "anchor": outcome.anchor,
            "items": fields.get("items", "-"),
            "stopped": outcome.stopped,
        },
        "completed_lesson": completed_entry.summary() if completed_entry else {
            "lesson_id": outcome.lesson_id,
            "title": outcome.lesson_id,
            "target_grade": current_band,
            "skill": "",
            "skill_name": "",
        },
        "carry_before": {
            "raw": outcome.carry,
            "seq": (carry_override or carry_before).seq,
            "window": carry_before.window or "-",
            "downs": carry_before.downs,
            "m_streak": carry_before.m_streak,
            "wc_streak": carry_before.wc_streak,
            "yc_streak": carry_before.yc_streak,
            "last_move_day": carry_before.last_move_day or "-",
            "hold": carry_before.hold or "",
        },
        "progression": {
            "bucket": prog.bucket,
            "decision": prog.decision,
            "prev_band": prog.prev_band,
            "next_band": prog.next_band,
            "next_seq": prog.next_seq,
            "rung_length": rt.catalog.rung_length_for_band(prog.next_band),
            "next_carry": prog.next_carry_str,
            "held": prog.held,
            "hold_code": prog.next_carry.hold,
            "flags": list(prog.flags),
            "flag_details": [
                {"code": f, "description": _describe_flag(f)}
                for f in prog.flags
            ],
            "skill_health": {
                "vector": prog.next_carry.skills,
                "by_skill": skill_vector_to_dict(prog.next_carry.skills),
                "order": list(SKILL_VECTOR_ORDER),
                "recommended_skill": prog.recommended_skill,
            },
            "rationale": prog.rationale,
        },
        "cooldown": {
            "status": unlock_status,
            "active": cooldown_active,
            "completed_at": completed_at,
            "completed_at_iso": completed_dt.isoformat() if completed_dt else None,
            "completed_date": completed_date.isoformat() if completed_date else None,
            "unlock_date": unlock_date.isoformat() if unlock_date else None,
            "today": current_day.isoformat(),
            "incomplete": incomplete_ticket,
            "missing_timestamp": missing_timestamp,
        },
        "next_lesson": next_entry.summary(),
        "next_launch_token": next_launch_token,
    }


def _resolve_launch_token(rt: AppRuntime, launch_token: str) -> dict[str, Any]:
    payload = rt.signer.verify_launch(launch_token)
    lesson_id = str(payload.get("lesson_id") or "").strip()
    if lesson_id:
        entry = rt.catalog.get_entry(lesson_id)
    else:
        band = int(payload.get("band", rt.catalog.min_band))
        seq = int(payload.get("seq", 1))
        entry = rt.catalog.lesson_for_slot(band, seq)
    carry_raw = str(payload.get("carry") or DEFAULT_CARRY)
    # Validate carry parses cleanly
    CarryState.parse(carry_raw, max_seq=rt.catalog.rung_length_for_band(entry.target_grade))
    return {
        "valid": True,
        "lesson": entry.summary(),
        "lesson_id": entry.lesson_id,
        "carry": carry_raw,
        "lock_lesson": bool(payload.get("lock_lesson", False)),
        "exp": payload.get("exp"),
    }


def _require_teacher_auth(request: Request, rt: AppRuntime) -> None:
    if not rt.teacher_pin:
        raise HTTPException(
            status_code=503,
            detail="Teacher console is disabled (set TEACHER_PIN in .env to enable).",
        )
    cookie = request.cookies.get(TEACHER_COOKIE_NAME)
    if not rt.signer.verify_teacher_cookie(cookie):
        raise HTTPException(status_code=401, detail="Teacher PIN authentication required.")


def create_app(
    *,
    lessons_dir: Path | str | None = None,
    session_secret: str | None = None,
    teacher_pin: str | None = None,
    backend: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    app_env: str | None = None,
    show_inspector: bool | None = None,
    cookie_secure: str | None = None,
    app_timezone: str | None = None,
    load_env_file: bool = True,
) -> FastAPI:
    if load_env_file:
        load_dotenv()

    resolved_env = (app_env or os.environ.get("APP_ENV", "dev")).strip().lower()
    is_prod = resolved_env in ("prod", "production")

    resolved_secret = (session_secret if session_secret is not None else os.environ.get("SESSION_SECRET", "")).strip()
    if is_prod:
        if not resolved_secret or resolved_secret == DEFAULT_DEV_SECRET or len(resolved_secret) < 24:
            raise RuntimeError(
                "APP_ENV=production requires a strong non-default SESSION_SECRET (>= 24 chars)."
            )
    elif not resolved_secret:
        resolved_secret = DEFAULT_DEV_SECRET

    resolved_pin = (teacher_pin if teacher_pin is not None else os.environ.get("TEACHER_PIN", "")).strip()
    if not resolved_pin and not is_prod:
        resolved_pin = DEFAULT_DEV_PIN

    if show_inspector is None:
        raw_ins = os.environ.get("SHOW_INSPECTOR", "").strip().lower()
        resolved_inspector = (not is_prod) if not raw_ins else raw_ins in ("1", "true", "yes", "on")
    else:
        resolved_inspector = bool(show_inspector)

    raw_cs = (cookie_secure if cookie_secure is not None else os.environ.get("COOKIE_SECURE", "auto")).strip().lower()
    if raw_cs in ("1", "true", "yes", "on"):
        resolved_cookie_secure = "true"
    elif raw_cs in ("0", "false", "no", "off"):
        resolved_cookie_secure = "false"
    else:
        resolved_cookie_secure = "auto"

    catalog = LessonCatalog.from_dir(
        lessons_dir if lessons_dir is not None else default_lessons_dir(),
        validate=True,
        strict_fail=is_prod,
    )
    signer = TokenSigner(secret=resolved_secret)
    http_client = httpx.Client(
        timeout=25.0,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )
    grader = SemanticGrader(
        backend=backend or "auto",
        model=model,
        base_url=base_url,
        http_post=_make_pooled_http_post(http_client),
    )

    rt = AppRuntime(
        app_env="production" if is_prod else "dev",
        show_inspector=resolved_inspector,
        cookie_secure=resolved_cookie_secure,
        tz=_resolve_timezone(app_timezone),
        catalog=catalog,
        signer=signer,
        teacher_pin=resolved_pin,
        grader=grader,
        http_client=http_client,
        rate_limiter=_RateLimiter(),
        grader_lock=threading.Lock(),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            rt.http_client.close()

    app = FastAPI(
        title="Guided Reading Coach (v2)",
        docs_url=None if is_prod else "/docs",
        redoc_url=None,
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )
    app.state.runtime = rt

    @app.middleware("http")
    async def security_and_body_cap(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH"):
            cl_header = request.headers.get("content-length")
            if cl_header:
                try:
                    if int(cl_header) > MAX_REQUEST_BODY_BYTES:
                        return JSONResponse(
                            {"detail": f"Request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)."},
                            status_code=413,
                        )
                except ValueError:
                    return JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
            body_bytes = await request.body()
            if len(body_bytes) > MAX_REQUEST_BODY_BYTES:
                return JSONResponse(
                    {"detail": f"Request body too large (max {MAX_REQUEST_BODY_BYTES} bytes)."},
                    status_code=413,
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self'; "
            "img-src 'self' data:; "
            "base-uri 'self'; "
            "form-action 'self'; "
            "frame-ancestors 'none'"
        )
        if request.url.path in ("/", "/teacher") or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _current_grader() -> SemanticGrader:
        with rt.grader_lock:
            return rt.grader

    async def _read_json(request: Request) -> dict[str, Any]:
        raw = await request.body()
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(obj, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object.")
        return obj

    # -------------------- Pages & Health --------------------

    @app.get("/", include_in_schema=False)
    async def student_page():
        return FileResponse(STATIC_DIR / "student.html")

    @app.get("/teacher", include_in_schema=False)
    async def teacher_page():
        return FileResponse(STATIC_DIR / "teacher.html")

    @app.get("/healthz")
    async def healthz():
        g = _current_grader()
        return {
            "status": "ok",
            "app_env": rt.app_env,
            "lessons_total": rt.catalog.total_count,
            "lessons_rung": rt.catalog.rung_count,
            "lessons_legacy": rt.catalog.legacy_count,
            "bands": rt.catalog.bands(include_legacy=False),
            "backend": g.backend,
            "model": g.resolved_model,
            "teacher_enabled": bool(rt.teacher_pin),
        }

    @app.get("/api/config")
    async def public_config():
        g = _current_grader()
        return {
            "app_env": rt.app_env,
            "show_inspector": rt.show_inspector,
            "backend": g.backend,
            "model": g.resolved_model,
            "bands": rt.catalog.bands(include_legacy=False),
            "rung_total": rt.catalog.rung_count,
            "legacy_total": rt.catalog.legacy_count,
            "teacher_enabled": bool(rt.teacher_pin),
            "skills": [{"id": k, "name": v} for k, v in CANONICAL_SKILLS.items()],
        }

    # -------------------- Student Catalog & Progression Routes --------------------

    @app.get("/api/catalog")
    async def get_catalog(
        include_legacy: bool = False,
        band: int | None = None,
        skill: str | None = None,
        starting_only: bool = True,
    ):
        allow_legacy = bool(include_legacy and rt.app_env != "production")
        entries = rt.catalog.list_entries(include_legacy=allow_legacy, band=band, skill=skill)
        if starting_only:
            entries = [
                e for e in entries
                if e.get("is_legacy") or rt.catalog.is_starting_lesson(e["lesson_id"])
            ]
        return {
            "lessons": entries,
            "bands": rt.catalog.bands(include_legacy=allow_legacy),
            "skills": [{"id": k, "name": v} for k, v in CANONICAL_SKILLS.items()],
            "include_legacy": allow_legacy,
            "starting_only": starting_only,
        }

    @app.post("/api/route-ticket")
    async def route_ticket(request: Request):
        body = await _read_json(request)
        ticket = str(body.get("ticket", "")).strip()
        if not ticket:
            raise HTTPException(status_code=400, detail="Paste a signed v5 exit ticket.")
        try:
            return _build_route_payload(rt, ticket)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/launch")
    async def verify_launch(request: Request):
        body = await _read_json(request)
        token = str(body.get("launch_token", "")).strip()
        if not token:
            raise HTTPException(status_code=400, detail="Missing launch_token.")
        try:
            return _resolve_launch_token(rt, token)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _sanitize_student_response(res: dict[str, Any]) -> dict[str, Any]:
        """Strip internal inspector fields and hide raw clue quotes while Spot the Line is active."""
        res.pop("inspector", None)
        wb = res.get("workbench") or {}
        if wb.get("spot_active"):
            for m in res.get("messages") or []:
                m.pop("clue", None)
        return res

    @app.post("/api/start")
    async def start_lesson(request: Request):
        body = await _read_json(request)
        launch_token = str(body.get("launch_token", "")).strip()
        lock_lesson = False
        try:
            if launch_token:
                resolved = _resolve_launch_token(rt, launch_token)
                lesson_id = resolved["lesson_id"]
                carry = resolved["carry"]
                lock_lesson = resolved["lock_lesson"]
            else:
                lesson_id = str(body.get("lesson_id", "")).strip()
                if not lesson_id:
                    band = int(body.get("band", rt.catalog.min_band))
                    seq = int(body.get("seq", 1))
                    lesson_id = rt.catalog.lesson_for_slot(band, seq).lesson_id
                entry = rt.catalog.get_entry(lesson_id)
                if entry.is_legacy and rt.app_env == "production":
                    raise HTTPException(status_code=403, detail="Legacy demo lessons are disabled in production.")
                if not entry.is_legacy and not rt.catalog.is_starting_lesson(entry.lesson_id):
                    raise HTTPException(
                        status_code=403,
                        detail=(
                            "Follow-up lessons require a completed exit ticket from a previous calendar day "
                            "(or a teacher launch link). Choose a starting lesson for your band and skill, or paste your exit ticket."
                        ),
                    )
                raw_carry = str(body.get("carry") or "").strip()
                carry = raw_carry if raw_carry else _initial_carry_for_entry(rt.catalog, entry)
                CarryState.parse(carry, max_seq=rt.catalog.rung_length_for_band(entry.target_grade))
            lesson = rt.catalog.get(lesson_id)
        except HTTPException:
            raise
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        engine = LessonEngine(lesson, _current_grader(), rt.signer)
        res = _sanitize_student_response(engine.start(carry=carry))
        res["lock_lesson"] = lock_lesson
        return res

    @app.post("/api/step")
    async def step_lesson(request: Request):
        if not rt.rate_limiter.allow("step", _client_ip(request), limit=120, window_sec=60.0):
            raise HTTPException(status_code=429, detail="Too many requests. Wait a few seconds and try again.")
        body = await _read_json(request)
        state_token = str(body.get("state_token", "")).strip()
        answer = str(body.get("answer", ""))
        if not state_token:
            raise HTTPException(status_code=400, detail="Missing state_token.")
        try:
            state = rt.signer.verify_state(state_token)
            lesson = rt.catalog.get(state.lesson_id)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        engine = LessonEngine(lesson, _current_grader(), rt.signer)
        res = await run_in_threadpool(engine.step, state_token, answer)
        _sanitize_student_response(res)

        # Attach stateless progression outcome + one-click next lesson launch token upon completion
        if res.get("phase") == "DONE" and res.get("ticket"):
            try:
                res["next_step"] = _build_route_payload(rt, res["ticket"])
            except Exception:
                res["next_step"] = None
        return res

    @app.post("/api/spot")
    async def spot_evidence(request: Request):
        if not rt.rate_limiter.allow("step", _client_ip(request), limit=180, window_sec=60.0):
            raise HTTPException(status_code=429, detail="Too many requests. Wait a few seconds and try again.")
        body = await _read_json(request)
        state_token = str(body.get("state_token", "")).strip()
        sentence_id = body.get("sentence_id")
        reveal = bool(body.get("reveal", False))
        if not state_token:
            raise HTTPException(status_code=400, detail="Missing state_token.")
        try:
            state = rt.signer.verify_state(state_token)
            lesson = rt.catalog.get(state.lesson_id)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        engine = LessonEngine(lesson, _current_grader(), rt.signer)
        res = engine.spot_evidence(
            state_token,
            sentence_id=str(sentence_id) if sentence_id is not None else None,
            reveal=reveal,
        )
        return _sanitize_student_response(res)

    @app.post("/api/challenge")
    async def challenge_call(request: Request):
        if not rt.rate_limiter.allow("step", _client_ip(request), limit=120, window_sec=60.0):
            raise HTTPException(status_code=429, detail="Too many requests. Wait a few seconds and try again.")
        body = await _read_json(request)
        state_token = str(body.get("state_token", "")).strip()
        defense = str(body.get("defense", ""))
        if not state_token:
            raise HTTPException(status_code=400, detail="Missing state_token.")
        try:
            state = rt.signer.verify_state(state_token)
            lesson = rt.catalog.get(state.lesson_id)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        engine = LessonEngine(lesson, _current_grader(), rt.signer)
        res = await run_in_threadpool(engine.challenge, state_token, defense)
        _sanitize_student_response(res)

        if res.get("phase") == "DONE" and res.get("ticket"):
            try:
                res["next_step"] = _build_route_payload(rt, res["ticket"])
            except Exception:
                res["next_step"] = None
        return res

    @app.post("/api/verify")
    async def verify_ticket(request: Request):
        body = await _read_json(request)
        ticket = str(body.get("ticket", "")).strip()
        if not ticket:
            raise HTTPException(status_code=400, detail="Missing ticket.")
        try:
            fields = rt.signer.verify_ticket(ticket)
            return {"valid": True, "fields": fields}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -------------------- Teacher Console (Stateless PIN Auth) --------------------

    @app.get("/api/teacher/session")
    async def teacher_session(request: Request):
        return {
            "authenticated": bool(rt.teacher_pin) and rt.signer.verify_teacher_cookie(request.cookies.get(TEACHER_COOKIE_NAME)),
            "teacher_enabled": bool(rt.teacher_pin),
            "app_env": rt.app_env,
        }

    @app.post("/api/teacher/login")
    async def teacher_login(request: Request, response: Response):
        if not rt.teacher_pin:
            raise HTTPException(
                status_code=503,
                detail="Teacher console is disabled (set TEACHER_PIN in .env).",
            )
        if not rt.rate_limiter.allow("teacher_pin", _client_ip(request), limit=10, window_sec=300.0):
            raise HTTPException(status_code=429, detail="Too many PIN attempts. Wait 5 minutes and try again.")
        body = await _read_json(request)
        pin = str(body.get("pin", "")).strip()
        if not pin or not hmac.compare_digest(pin, rt.teacher_pin):
            raise HTTPException(status_code=401, detail="Invalid Teacher PIN.")
        cookie_val = rt.signer.sign_teacher_cookie(ttl_seconds=8 * 3600)
        response.set_cookie(
            key=TEACHER_COOKIE_NAME,
            value=cookie_val,
            httponly=True,
            samesite="lax",
            secure=_is_cookie_secure(request, rt),
            max_age=8 * 3600,
            path="/",
        )
        return {"authenticated": True}

    @app.post("/api/teacher/logout")
    async def teacher_logout(response: Response):
        response.delete_cookie(key=TEACHER_COOKIE_NAME, path="/")
        return {"authenticated": False}

    @app.post("/api/teacher/decode")
    async def teacher_decode(request: Request):
        _require_teacher_auth(request, rt)
        body = await _read_json(request)
        raw_tickets: list[str] = []
        if isinstance(body.get("tickets"), list):
            raw_tickets = [str(t).strip() for t in body["tickets"] if str(t).strip()]
        elif body.get("ticket"):
            raw_tickets = [line.strip() for line in str(body["ticket"]).splitlines() if line.strip()]
        if not raw_tickets:
            raise HTTPException(status_code=400, detail="Provide at least one v5 exit ticket.")

        decoded: list[dict[str, Any]] = []
        for raw in raw_tickets[:50]:
            try:
                info = _build_route_payload(rt, raw)
                # Also pre-mint a cleared-hold launch link if currently held
                if info["progression"]["held"]:
                    next_band = info["progression"]["next_band"]
                    cleared_carry = CarryState.parse(
                        info["progression"]["next_carry"],
                        max_seq=rt.catalog.rung_length_for_band(next_band),
                    ).clear_hold(reset_seq=True)
                    resume_entry = rt.catalog.lesson_for_slot(next_band, 1)
                    clear_tok = rt.signer.sign_launch(
                        {
                            "lesson_id": resume_entry.lesson_id,
                            "carry": cleared_carry.serialize(),
                            "lock_lesson": False,
                        },
                        ttl_seconds=DEFAULT_LAUNCH_TTL_DAYS * 86400,
                    )
                    info["clear_hold_preview"] = {
                        "band": next_band,
                        "lesson": resume_entry.summary(),
                        "carry": cleared_carry.serialize(),
                        "launch_token": clear_tok,
                        "launch_path": f"/?launch={clear_tok}",
                    }
                elif info["cooldown"]["active"]:
                    early_tok = rt.signer.sign_launch(
                        {
                            "lesson_id": info["next_lesson"]["lesson_id"],
                            "carry": info["progression"]["next_carry"],
                            "lock_lesson": False,
                        },
                        ttl_seconds=DEFAULT_LAUNCH_TTL_DAYS * 86400,
                    )
                    info["early_unlock_preview"] = {
                        "band": info["progression"]["next_band"],
                        "seq": info["progression"]["next_seq"],
                        "lesson": info["next_lesson"],
                        "carry": info["progression"]["next_carry"],
                        "launch_token": early_tok,
                        "launch_path": f"/?launch={early_tok}",
                    }
                decoded.append(info)
            except (ValueError, KeyError) as exc:
                decoded.append({"valid": False, "raw": raw[:80], "error": str(exc)})
        return {"results": decoded, "triage": _build_class_triage(decoded)}

    @app.post("/api/teacher/mint-link")
    async def teacher_mint_link(request: Request):
        _require_teacher_auth(request, rt)
        body = await _read_json(request)
        try:
            lock_lesson = bool(body.get("lock_lesson", False))
            expires_days_raw = body.get("expires_days", DEFAULT_LAUNCH_TTL_DAYS)
            ttl_seconds: int | None = None
            if expires_days_raw not in (None, "", 0, "0"):
                days = int(expires_days_raw)
                if days > 0:
                    ttl_seconds = min(days, 365) * 86400

            explicit_carry = str(body.get("carry") or "").strip()
            from_ticket = str(body.get("from_ticket") or "").strip()
            clear_hold = bool(body.get("clear_hold", False))
            carry_str: str | None = explicit_carry or None
            if from_ticket:
                routed = _build_route_payload(rt, from_ticket)
                carry_str = routed["progression"]["next_carry"]
                if clear_hold:
                    c_obj = CarryState.parse(carry_str, max_seq=12).clear_hold(reset_seq=True)
                    carry_str = c_obj.serialize()
                default_band = routed["progression"]["next_band"]
                default_seq = 1 if clear_hold else routed["progression"]["next_seq"]
            else:
                default_band = rt.catalog.min_band
                default_seq = 1

            lesson_id = str(body.get("lesson_id") or "").strip()
            if lesson_id:
                entry = rt.catalog.get_entry(lesson_id)
            else:
                band = int(body.get("band") or default_band)
                seq = int(body.get("seq") or default_seq)
                entry = rt.catalog.lesson_for_slot(band, seq)

            if not carry_str:
                carry_str = _initial_carry_for_entry(rt.catalog, entry)
            CarryState.parse(carry_str, max_seq=rt.catalog.rung_length_for_band(entry.target_grade))
            token = rt.signer.sign_launch(
                {
                    "lesson_id": entry.lesson_id,
                    "carry": carry_str,
                    "lock_lesson": lock_lesson,
                },
                ttl_seconds=ttl_seconds,
            )
            return {
                "launch_token": token,
                "launch_path": f"/?launch={token}",
                "lesson": entry.summary(),
                "carry": carry_str,
                "lock_lesson": lock_lesson,
                "expires_days": int(expires_days_raw) if ttl_seconds else None,
            }
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/teacher/override")
    async def teacher_override_hold(request: Request):
        """In-class over-the-shoulder PIN unlock for a student hold or same-day lock (never sets a teacher cookie)."""
        if not rt.teacher_pin:
            raise HTTPException(status_code=503, detail="Teacher override disabled (TEACHER_PIN not set).")
        if not rt.rate_limiter.allow("teacher_pin", _client_ip(request), limit=10, window_sec=300.0):
            raise HTTPException(status_code=429, detail="Too many PIN attempts. Wait 5 minutes and try again.")
        body = await _read_json(request)
        pin = str(body.get("pin", "")).strip()
        if not pin or not hmac.compare_digest(pin, rt.teacher_pin):
            raise HTTPException(status_code=401, detail="Invalid Teacher PIN.")
        ticket = str(body.get("ticket", "")).strip()
        if not ticket:
            raise HTTPException(status_code=400, detail="Missing student ticket to override.")
        try:
            routed = _build_route_payload(rt, ticket)
            if routed["cooldown"]["incomplete"]:
                raise ValueError("Cannot override an incomplete/stopped ticket.")
            mode = str(body.get("mode") or "").strip().lower()
            requested_band = body.get("target_band")
            is_cooldown_only = (
                (mode == "cooldown" or (not routed["progression"]["held"] and routed["cooldown"]["active"]))
                and requested_band in (None, "")
            )
            if is_cooldown_only:
                target_band = routed["progression"]["next_band"]
                target_seq = routed["progression"]["next_seq"]
                next_carry = routed["progression"]["next_carry"]
                entry = rt.catalog.lesson_for_slot(target_band, target_seq)
            else:
                target_band = int(requested_band or routed["progression"]["next_band"])
                target_band = max(rt.catalog.min_band, min(rt.catalog.max_band, target_band))
                cleared = CarryState.parse(
                    routed["progression"]["next_carry"],
                    max_seq=rt.catalog.rung_length_for_band(target_band),
                ).clear_hold(reset_seq=True)
                next_carry = cleared.serialize()
                entry = rt.catalog.lesson_for_slot(target_band, 1)
            token = rt.signer.sign_launch(
                {
                    "lesson_id": entry.lesson_id,
                    "carry": next_carry,
                    "lock_lesson": False,
                },
                ttl_seconds=DEFAULT_LAUNCH_TTL_DAYS * 86400,
            )
            return {
                "cleared": True,
                "mode": "cooldown" if is_cooldown_only else "hold",
                "target_band": target_band,
                "target_seq": entry.rung_seq or 1,
                "carry": next_carry,
                "lesson": entry.summary(),
                "launch_token": token,
            }
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/teacher/catalog")
    async def teacher_catalog(request: Request):
        _require_teacher_auth(request, rt)
        return rt.catalog.band_skill_matrix(include_legacy=True)

    @app.get("/api/teacher/backends")
    async def teacher_backends(request: Request):
        _require_teacher_auth(request, rt)
        g = _current_grader()
        switching_enabled = rt.app_env != "production"
        return {
            "active": {
                "backend": g.backend,
                "model": g.resolved_model,
                "base_url": g.resolved_base_url,
            },
            "backends": list_configured_backends(),
            "selectable": list(SELECTABLE_BACKENDS),
            "switching_enabled": switching_enabled,
            "note": (
                "Changes here apply immediately in this server process (ideal for local dev/testing). "
                "For persistent multi-worker production, set GRADER_BACKEND (and provider keys/models) in .env and restart."
                if switching_enabled
                else "Runtime backend switching is disabled in production. Configure GRADER_BACKEND and provider settings in .env and restart the server."
            ),
        }

    @app.post("/api/teacher/backend")
    async def teacher_set_backend(request: Request):
        _require_teacher_auth(request, rt)
        if rt.app_env == "production":
            raise HTTPException(
                status_code=403,
                detail="Runtime backend switching is disabled in production. Configure GRADER_BACKEND in .env and restart.",
            )
        body = await _read_json(request)
        requested = str(body.get("backend", "")).strip().lower()
        if requested not in ALL_BACKENDS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported backend {requested!r}. Choose one of: {', '.join(SELECTABLE_BACKENDS)}.",
            )
        missing = _backend_missing_env_hint(requested)
        if missing:
            raise HTTPException(status_code=400, detail=f"Cannot switch to {requested}: {missing}.")

        model_val = str(body.get("model") or "").strip() or None
        if model_val is not None:
            if ".." in model_val or not SAFE_MODEL_NAME_RE.match(model_val):
                raise HTTPException(status_code=400, detail="Invalid model name override.")

        base_url_val = str(body.get("base_url") or "").strip() or None
        if base_url_val is not None:
            if requested != "local-llm":
                raise HTTPException(
                    status_code=400,
                    detail="base_url override is only allowed for the local-llm backend.",
                )
            parsed = urlparse(base_url_val)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid base_url: must be an http:// or https:// URL.",
                )

        new_grader = SemanticGrader(
            backend=requested,
            model=model_val,
            base_url=base_url_val,
            http_post=_make_pooled_http_post(rt.http_client),
        )
        with rt.grader_lock:
            rt.grader = new_grader
        return {
            "active": {
                "backend": new_grader.backend,
                "model": new_grader.resolved_model,
                "base_url": new_grader.resolved_base_url,
            },
            "backends": list_configured_backends(),
            "switching_enabled": True,
        }

    return app


app = create_app()
