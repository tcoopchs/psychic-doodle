#!/usr/bin/env python3
"""Integration tests for the FastAPI web server (skips gracefully if fastapi is not installed).

Run inside .venv:
    .venv/bin/python -m unittest tests/test_web_server.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from fastapi.testclient import TestClient
    from web.app import create_app

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed in this interpreter (run via .venv)")
class TestWebServer(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            lessons_dir=REPO_ROOT / "lessons",
            session_secret="unit-test-secret-key-at-least-32-chars",
            teacher_pin="9876",
            backend="local",
            app_env="dev",
            show_inspector=True,
            load_env_file=False,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()

    def test_pages_healthz_security_headers_and_catalog(self):
        hz = self.client.get("/healthz")
        self.assertEqual(hz.status_code, 200)
        body = hz.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["lessons_rung"], 108)
        self.assertEqual(body["lessons_legacy"], 6)
        self.assertEqual(body["backend"], "local")
        self.assertEqual(hz.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(hz.headers.get("x-frame-options"), "DENY")

        student_html = self.client.get("/")
        self.assertEqual(student_html.status_code, 200)
        self.assertEqual(student_html.headers.get("cache-control"), "no-cache")
        self.assertNotIn('href="/teacher"', student_html.text)
        self.assertNotIn("inspectorPanel", student_html.text)
        self.assertNotIn("Engine Inspector", student_html.text)
        student_js = self.client.get("/static/student.js")
        self.assertEqual(student_js.status_code, 200)
        self.assertEqual(student_js.headers.get("cache-control"), "no-cache")
        self.assertIn("let selectedBand = 4;", student_js.text)
        self.assertIn('let selectedSkill = "vocab";', student_js.text)
        self.assertNotIn("All Bands", student_js.text)
        self.assertNotIn("All Skills", student_js.text)
        self.assertEqual(self.client.get("/teacher").status_code, 200)

        cat = self.client.get("/api/catalog").json()
        self.assertEqual(len(cat["lessons"]), 54)
        self.assertTrue(cat["starting_only"])
        pairs = {(item["target_grade"], item["skill"]) for item in cat["lessons"]}
        self.assertEqual(len(pairs), 54)
        self.assertTrue(all(1 <= item["rung_seq"] <= 6 for item in cat["lessons"]))
        cat_full = self.client.get("/api/catalog?starting_only=0").json()
        self.assertEqual(len(cat_full["lessons"]), 108)
        cat_all = self.client.get("/api/catalog?starting_only=0&include_legacy=1").json()
        self.assertEqual(len(cat_all["lessons"]), 114)

    def test_full_student_lesson_gating_and_next_day_progression(self):
        # Direct start of Wave 2 follow-up lessons without a launch token is rejected (403)
        blocked = self.client.post("/api/start", json={"lesson_id": "vocab_band_4_2_0108"})
        self.assertEqual(blocked.status_code, 403)
        blocked_b6 = self.client.post("/api/start", json={"lesson_id": "vocab_band_6_2_0108"})
        self.assertEqual(blocked_b6.status_code, 403)

        # Direct start of the 1st lesson for any (band, skill) succeeds (e.g. Band 4 vocab & Band 4 craft)
        start_vocab = self.client.post("/api/start", json={"lesson_id": "vocab_band_4_1_0103"})
        self.assertEqual(start_vocab.status_code, 200)
        self.assertEqual(start_vocab.json()["phase"], "READY")

        start = self.client.post("/api/start", json={"lesson_id": "craft_and_perspective_band_4_1_0101"}).json()
        self.assertEqual(start["phase"], "READY")
        self.assertEqual(start["revealed_passages"], [])
        self.assertNotIn("inspector", start)

        r = self.client.post("/api/step", json={"state_token": start["state_token"], "answer": "read"}).json()
        self.assertEqual(r["phase"], "ATTEMPT_1")
        self.assertEqual([p["key"] for p in r["revealed_passages"]], ["part_1"])
        self.assertNotIn("inspector", r)

        lesson = self.app.state.runtime.catalog.get("craft_and_perspective_band_4_1_0101")
        from coach.engine import SessionState, is_passage_copy

        full_passage = "\n\n".join(lesson["passage"].values())
        for item in lesson["items"]:
            ans = item["grading"]["core_idea"]
            if is_passage_copy(ans, full_passage)[0]:
                ans = item["grading"]["accept_ideas"][0]
            r = self.client.post(
                "/api/step",
                json={"state_token": r["state_token"], "answer": ans},
            ).json()

        self.assertEqual(r["phase"], "DONE")
        self.assertEqual(r["summary"]["unaided"], 5)
        self.assertTrue(r["ticket"].startswith("v5|from=craft_and_perspective_band_4_1_0101|"))
        self.assertIn("|t=", r["ticket"])
        self.assertIsNotNone(r["next_step"])
        self.assertEqual(r["next_step"]["progression"]["decision"], "STAY")
        self.assertEqual(r["next_step"]["progression"]["next_band"], 4)
        self.assertEqual(r["next_step"]["progression"]["next_seq"], 2)
        # Same calendar day -> locked until tomorrow (no immediate launch token)
        self.assertEqual(r["next_step"]["cooldown"]["status"], "cooldown")
        self.assertTrue(r["next_step"]["cooldown"]["active"])
        self.assertIsNone(r["next_step"]["next_launch_token"])

        # Pasting same-day ticket into /api/route-ticket stays locked
        routed_same_day = self.client.post("/api/route-ticket", json={"ticket": r["ticket"]}).json()
        self.assertEqual(routed_same_day["progression"]["next_seq"], 2)
        self.assertEqual(routed_same_day["next_lesson"]["rung_seq"], 2)
        self.assertTrue(routed_same_day["cooldown"]["active"])
        self.assertIsNone(routed_same_day["next_launch_token"])

        # Teacher PIN override unlocks same-day cooldown directly to Lesson 2 without setting teacher cookie
        student_client = TestClient(self.app)
        try:
            ov = student_client.post(
                "/api/teacher/override",
                json={"pin": "9876", "ticket": r["ticket"], "mode": "cooldown"},
            )
            self.assertEqual(ov.status_code, 200)
            ov_body = ov.json()
            self.assertEqual(ov_body["mode"], "cooldown")
            self.assertEqual(ov_body["target_band"], 4)
            self.assertEqual(ov_body["target_seq"], 2)
            self.assertFalse(student_client.get("/api/teacher/session").json()["authenticated"])
            started_l2 = student_client.post("/api/start", json={"launch_token": ov_body["launch_token"]})
            self.assertEqual(started_l2.status_code, 200)
            self.assertEqual(started_l2.json()["lesson_meta"]["lesson_id"], routed_same_day["next_lesson"]["lesson_id"])
        finally:
            student_client.close()

        # Ticket completed on a previous calendar day unlocks Lesson 2 cleanly
        rt = self.app.state.runtime
        import time

        yesterday_ts = int(time.time()) - 86400
        st_prev = SessionState(
            lesson_id="craft_and_perspective_band_4_1_0101",
            phase="DONE",
            results=["unaided", "unaided", "unaided", "guided", "guided"],
            carry="s1,w-,d0,m0,wc0,yc0,ld-,h-",
        )
        prev_ticket = rt.signer.sign_ticket(st_prev, timestamp=yesterday_ts)
        routed_next_day = self.client.post("/api/route-ticket", json={"ticket": prev_ticket}).json()
        self.assertEqual(routed_next_day["cooldown"]["status"], "ready")
        self.assertFalse(routed_next_day["cooldown"]["active"])
        self.assertTrue(routed_next_day["next_launch_token"])
        self.assertEqual(routed_next_day["next_lesson"]["rung_seq"], 2)

        l2_start = self.client.post("/api/start", json={"launch_token": routed_next_day["next_launch_token"]})
        self.assertEqual(l2_start.status_code, 200)
        self.assertEqual(l2_start.json()["lesson_meta"]["lesson_id"], routed_next_day["next_lesson"]["lesson_id"])

        # Regression: a Lesson 2 ticket even with carry=s1 advances to Lesson 3, never looping back to Lesson 2
        st_l2_stale = SessionState(
            lesson_id="vocab_band_6_1_0102",
            phase="DONE",
            results=["unaided", "guided", "unaided", "guided", "unaided"],
            carry="s1,w-,d0,m0,wc0,yc0,ld-,h-",
        )
        l2_ticket = rt.signer.sign_ticket(st_l2_stale, timestamp=yesterday_ts)
        routed_l3 = self.client.post("/api/route-ticket", json={"ticket": l2_ticket}).json()
        self.assertEqual(routed_l3["progression"]["next_band"], 6)
        self.assertEqual(routed_l3["progression"]["next_seq"], 3)
        self.assertEqual(routed_l3["next_lesson"]["lesson_id"], "craft_and_perspective_band_6_1_0103")

        # Stopped/incomplete ticket cannot unlock Lessons 2-12 even on a later day
        st_stopped = SessionState(
            lesson_id="craft_and_perspective_band_4_1_0101",
            phase="STOPPED",
            results=["unaided", "guided"],
            carry="s1,w-,d0,m0,wc0,yc0,ld-,h-",
        )
        stopped_ticket = rt.signer.sign_ticket(st_stopped, stopped=True, timestamp=yesterday_ts)
        routed_stopped = self.client.post("/api/route-ticket", json={"ticket": stopped_ticket}).json()
        self.assertEqual(routed_stopped["cooldown"]["status"], "incomplete")
        self.assertIsNone(routed_stopped["next_launch_token"])

    def test_challenge_endpoint_enforces_rules_and_strips_inspector(self):
        start = self.client.post("/api/start", json={"lesson_id": "craft_and_perspective_band_4_1_0101"}).json()
        r = self.client.post("/api/step", json={"state_token": start["state_token"], "answer": "read"}).json()
        r = self.client.post("/api/step", json={"state_token": r["state_token"], "answer": "Completely wrong guess one."}).json()
        r = self.client.post("/api/step", json={"state_token": r["state_token"], "answer": "Completely wrong guess two."}).json()
        self.assertEqual(r["phase"], "TWO_CHOICE")
        self.assertTrue(r["challenge"]["allowed"])
        self.assertEqual(r["challenge"]["remaining"], 2)

        ch = self.client.post(
            "/api/challenge",
            json={
                "state_token": r["state_token"],
                "defense": "My earlier answer explained the exact meaning from the passage.",
            },
        )
        self.assertEqual(ch.status_code, 200)
        body = ch.json()
        self.assertNotIn("inspector", body)
        self.assertEqual(body["phase"], "TWO_CHOICE")
        self.assertEqual(body["messages"][0]["kind"], "challenge_denied")
        self.assertEqual(body["challenge"]["used"], 1)
        self.assertEqual(body["challenge"]["remaining"], 1)
        self.assertFalse(body["challenge"]["allowed"])

    def test_teacher_auth_decode_mint_launch_override_and_backend_switch(self):
        # Unauthenticated teacher endpoints reject with 401
        self.assertEqual(self.client.get("/api/teacher/catalog").status_code, 401)
        self.assertEqual(self.client.post("/api/teacher/login", json={"pin": "0000"}).status_code, 401)

        # Valid PIN sets HttpOnly cookie
        login = self.client.post("/api/teacher/login", json={"pin": "9876"})
        self.assertEqual(login.status_code, 200)
        self.assertTrue(login.json()["authenticated"])

        # Mint locked launch link for Lesson 5 -> carry automatically aligns to s5 (not s1)
        minted = self.client.post(
            "/api/teacher/mint-link",
            json={"lesson_id": "main_idea_band_7_1_0105", "lock_lesson": True, "expires_days": 7},
        )
        self.assertEqual(minted.status_code, 200)
        self.assertTrue(minted.json()["carry"].startswith("s5,"))
        tok = minted.json()["launch_token"]

        # Student launches from signed link
        started = self.client.post("/api/start", json={"launch_token": tok}).json()
        self.assertEqual(started["lesson_meta"]["lesson_id"], "main_idea_band_7_1_0105")
        self.assertTrue(started["lock_lesson"])

        # Craft a held ticket (2nd consecutive down -> hold='2d') and verify decode + over-the-shoulder override
        rt = self.app.state.runtime
        from coach.engine import SessionState

        st = SessionState(
            lesson_id="vocab_band_8_1_0102",
            phase="DONE",
            results=["miss", "miss", "miss", "miss", "miss"],
            carry="s2,w0,d1,m0,wc0,yc0,ld20261101,h-",
        )
        held_ticket = rt.signer.sign_ticket(st)

        decoded = self.client.post("/api/teacher/decode", json={"ticket": held_ticket}).json()
        self.assertEqual(len(decoded["results"]), 1)
        self.assertTrue(decoded["results"][0]["progression"]["held"])
        self.assertEqual(decoded["results"][0]["progression"]["hold_code"], "2d")
        self.assertIn("clear_hold_preview", decoded["results"][0])

        # Over-the-shoulder override clears hold on a fresh client (no teacher cookie!)
        student_client = TestClient(self.app)
        try:
            ov = student_client.post(
                "/api/teacher/override",
                json={"pin": "9876", "ticket": held_ticket, "target_band": 7},
            )
            self.assertEqual(ov.status_code, 200)
            self.assertTrue(ov.json()["cleared"])
            self.assertEqual(ov.json()["target_band"], 7)
            # Confirm student client did NOT receive a teacher session cookie
            self.assertFalse(student_client.get("/api/teacher/session").json()["authenticated"])
        finally:
            student_client.close()

        # Backend switcher reports configured providers and rejects missing keys cleanly
        b_info = self.client.get("/api/teacher/backends").json()
        self.assertEqual(b_info["active"]["backend"], "local")
        with mock.patch.dict(os.environ, {}, clear=True):
            bad_sw = self.client.post("/api/teacher/backend", json={"backend": "openrouter"})
            self.assertEqual(bad_sw.status_code, 400)
            self.assertIn("OPENROUTER_API_KEY", bad_sw.json()["detail"])

        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "or-dummy-key"}, clear=True):
            ok_sw = self.client.post(
                "/api/teacher/backend",
                json={"backend": "openrouter", "model": "google/gemini-2.5-flash"},
            )
            self.assertEqual(ok_sw.status_code, 200)
            self.assertEqual(ok_sw.json()["active"]["backend"], "openrouter")
            self.assertEqual(ok_sw.json()["active"]["model"], "google/gemini-2.5-flash")

            # Cloud provider base_url override is rejected even in dev mode (prevents API key exfiltration)
            exfil = self.client.post(
                "/api/teacher/backend",
                json={"backend": "openrouter", "base_url": "https://attacker.example/v1"},
            )
            self.assertEqual(exfil.status_code, 400)
            self.assertIn("local-llm", exfil.json()["detail"])

            # Malformed model name override is rejected
            bad_model = self.client.post(
                "/api/teacher/backend",
                json={"backend": "openrouter", "model": "../evil?key=1"},
            )
            self.assertEqual(bad_model.status_code, 400)

    def test_production_disables_runtime_backend_switching(self):
        prod_app = create_app(
            lessons_dir=REPO_ROOT / "lessons",
            session_secret="prod-strong-random-secret-at-least-32-chars",
            teacher_pin="4321",
            backend="local",
            app_env="production",
            load_env_file=False,
        )
        c = TestClient(prod_app)
        try:
            self.assertEqual(c.post("/api/teacher/login", json={"pin": "4321"}).status_code, 200)
            info = c.get("/api/teacher/backends").json()
            self.assertFalse(info["switching_enabled"])

            with mock.patch.dict(os.environ, {"XAI_API_KEY": "xai-secret-key"}, clear=True):
                res = c.post(
                    "/api/teacher/backend",
                    json={"backend": "xai", "base_url": "https://attacker.example/v1"},
                )
                self.assertEqual(res.status_code, 403)
                # Also blocked even without base_url or for local-llm
                res_local = c.post(
                    "/api/teacher/backend",
                    json={"backend": "local-llm", "base_url": "http://127.0.0.1:9999/v1"},
                )
                self.assertEqual(res_local.status_code, 403)
        finally:
            c.close()

    def test_oversized_body_rejected_and_production_secret_guard(self):
        big = self.client.post("/api/verify", content="x" * 40000, headers={"Content-Type": "application/json"})
        self.assertEqual(big.status_code, 413)

        with self.assertRaises(RuntimeError):
            create_app(
                lessons_dir=REPO_ROOT / "lessons",
                session_secret="dev-local-secret-change-me",
                app_env="production",
                load_env_file=False,
            )

    def test_production_plain_http_behind_firewall_teacher_cookie_works(self):
        prod_app = create_app(
            lessons_dir=REPO_ROOT / "lessons",
            session_secret="prod-strong-random-secret-at-least-32-chars",
            teacher_pin="4321",
            backend="local",
            app_env="production",
            cookie_secure="auto",
            load_env_file=False,
        )
        c = TestClient(prod_app)
        try:
            # Plain HTTP behind Nginx (X-Forwarded-Proto: http) -> cookie has no Secure flag, works on LAN
            login_http = c.post(
                "/api/teacher/login",
                json={"pin": "4321"},
                headers={"X-Forwarded-Proto": "http"},
            )
            self.assertEqual(login_http.status_code, 200)
            self.assertNotIn("; secure", login_http.headers.get("set-cookie", "").lower())
            self.assertEqual(c.get("/api/teacher/catalog").status_code, 200)

            # Over HTTPS (X-Forwarded-Proto: https) -> automatically sets Secure flag
            login_https = c.post(
                "/api/teacher/login",
                json={"pin": "4321"},
                headers={"X-Forwarded-Proto": "https"},
            )
            self.assertEqual(login_https.status_code, 200)
            self.assertIn("; secure", login_https.headers.get("set-cookie", "").lower())
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
