import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chat_service import process_chat_message  # noqa: E402
from nlp_engine import (  # noqa: E402
    CSVValidationError,
    FALLBACK_ANSWER,
    NightfallRetriever,
    load_csv_file,
    parse_csv_knowledge,
)
from server import create_server  # noqa: E402


class TestNLPEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = load_csv_file(PROJECT_ROOT / "data" / "anime_club_faq.csv")
        cls.retriever = NightfallRetriever(cls.entries)

    def test_sample_csv_loads_all_categories(self) -> None:
        categories = {e.category for e in self.entries}
        self.assertEqual(
            categories,
            {
                "meetings",
                "membership",
                "events",
                "rules",
                "screenings",
                "recommendations",
                "contact",
                "accessibility",
                "location",
                "fees",
            },
        )
        self.assertEqual(len(self.entries), 16)
        self.assertIn("schedule", self.entries[0].keywords)

    def test_greetings_thanks_and_farewells_bypass_not_found(self) -> None:
        for msg, expected_intent in [
            ("hello", "greeting"),
            ("hi", "greeting"),
            ("hey", "greeting"),
            ("Thanks!", "thanks"),
            ("thank you", "thanks"),
            ("bye", "farewell"),
            ("Goodbye!", "farewell"),
        ]:
            with self.subTest(msg=msg):
                res = self.retriever.answer_question(msg)
                self.assertEqual(res["mode"], "social")
                self.assertEqual(res["social_intent"], expected_intent)
                self.assertNotEqual(res["answer"], FALLBACK_ANSWER)
                self.assertIn("Mugen", res["answer"] if expected_intent == "greeting" else "Mugen")

    def test_greeting_prefix_still_answers_club_question(self) -> None:
        res = self.retriever.answer_question("Hi Mugen, when does the club meet?")
        self.assertTrue(res["matched"])
        self.assertEqual(res["mode"], "club_guide")
        self.assertEqual(res["source"]["category"], "meetings")

    def test_grounded_queries_match_expected_categories(self) -> None:
        cases = [
            ("When does the club meet?", "meetings", "REPLACE WITH VERIFIED MEETING DAY"),
            ("How long are meetings?", "meetings", "REPLACE WITH VERIFIED MEETING DURATION"),
            ("How can I join the anime club?", "membership", "REPLACE WITH VERIFIED SIGN-UP STEPS"),
            ("Who can join?", "membership", "REPLACE WITH VERIFIED MEMBERSHIP ELIGIBILITY"),
            ("Is there a membership fee?", "fees", "REPLACE WITH VERIFIED FEE OR DUES"),
            ("What are the club rules?", "rules", "REPLACE WITH VERIFIED CODE OF CONDUCT"),
            ("Can I bring a guest?", "rules", "REPLACE WITH VERIFIED GUEST POLICY"),
            ("What anime are we screening next?", "screenings", "REPLACE WITH VERIFIED SCREENING TITLE"),
            ("How are screening titles chosen?", "screenings", "REPLACE WITH VERIFIED PROCESS FOR NOMINATING"),
            ("What upcoming events are planned?", "events", "REPLACE WITH VERIFIED UPCOMING EVENTS"),
            ("What beginner-friendly anime does the club recommend?", "recommendations", "REPLACE WITH VERIFIED CLUB-APPROVED STARTER ANIME"),
            ("How can I contact the club?", "contact", "REPLACE WITH VERIFIED CLUB EMAIL"),
            ("Who should I contact about accessibility needs?", "accessibility", "REPLACE WITH VERIFIED ACCESSIBILITY CONTACT"),
            ("Where does the club meet?", "location", "REPLACE WITH VERIFIED BUILDING"),
        ]
        for query, expected_cat, expected_snippet in cases:
            with self.subTest(query=query):
                res = self.retriever.answer_question(query)
                self.assertTrue(res["matched"], f"Expected match for: {query}")
                self.assertEqual(res["source"]["category"], expected_cat)
                self.assertIn(expected_snippet, res["answer"])

    def test_out_of_scope_queries_do_not_hallucinate(self) -> None:
        out_of_scope = [
            "What is the club president's personal phone number?",
            "Can you solve my calculus homework?",
            "Where can I order pizza near campus?",
            "Who won the 2022 World Cup?",
        ]
        for query in out_of_scope:
            with self.subTest(query=query):
                res = self.retriever.answer_question(query)
                self.assertFalse(res["matched"], f"Should not match: {query}")
                self.assertEqual(res["answer"], FALLBACK_ANSWER)
                self.assertIsNone(res["source"])

    def test_empty_query_returns_prompt(self) -> None:
        res = self.retriever.answer_question("   ")
        self.assertFalse(res["matched"])
        self.assertIsNone(res["source"])

    def test_csv_validation_errors(self) -> None:
        with self.assertRaises(CSVValidationError):
            parse_csv_knowledge("")

        with self.assertRaises(CSVValidationError):
            parse_csv_knowledge("category,question\nmeetings,When?")

        with self.assertRaises(CSVValidationError):
            parse_csv_knowledge("category,question,answer,keywords\nmeetings,When?,,time")

        with self.assertRaises(CSVValidationError):
            parse_csv_knowledge("category,question,answer,keywords\n")

    def test_bom_csv_supported(self) -> None:
        bom_csv = (
            "\ufeffCategory,Question,Answer,Keywords\n"
            "meetings,When do we meet?,Fridays at 4 PM.,meeting,friday\n"
        )
        entries = parse_csv_knowledge(bom_csv)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].category, "meetings")


class TestThreeModeChatService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = load_csv_file(PROJECT_ROOT / "data" / "anime_club_faq.csv")
        cls.retriever = NightfallRetriever(cls.entries)

    def test_private_club_question_never_calls_web_search(self) -> None:
        with patch("chat_service.search_web") as mock_search:
            res = process_chat_message(
                "What is the club president's personal phone number?",
                self.retriever,
            )
            mock_search.assert_not_called()
            self.assertEqual(res["mode"], "club_guide")
            self.assertFalse(res["matched"])
            self.assertFalse(res["web_search_used"])

    def test_web_search_unconfigured_does_not_claim_search_happened(self) -> None:
        with patch.dict(os.environ, {"TAVILY_API_KEY": "", "BRAVE_SEARCH_API_KEY": ""}, clear=False):
            res = process_chat_message("What is the latest anime news in 2026?", self.retriever)
            self.assertEqual(res["mode"], "web_search")
            self.assertFalse(res["web_search_used"])
            self.assertEqual(res["web_sources"], [])
            self.assertIn("not configured", res["answer"].lower())

    def test_web_search_configured_returns_citations(self) -> None:
        fake_search = {
            "attempted": True,
            "ok": True,
            "provider": "tavily",
            "results": [
                {
                    "title": "Spring Anime Season Preview",
                    "url": "https://example.com/anime-news",
                    "published_date": "2026-04-01",
                    "snippet": "Several new original series premiere this spring.",
                }
            ],
            "error": None,
        }
        with patch("chat_service.get_web_search_status", return_value={"configured": True, "provider": "tavily"}):
            with patch("chat_service.search_web", return_value=fake_search):
                with patch("chat_service.get_llm_status", return_value={"configured": False, "provider": None, "model": None}):
                    res = process_chat_message("What is the latest anime news in 2026?", self.retriever)
                    self.assertEqual(res["mode"], "web_search")
                    self.assertTrue(res["web_search_used"])
                    self.assertEqual(len(res["web_sources"]), 1)
                    self.assertEqual(res["web_sources"][0]["url"], "https://example.com/anime-news")
                    self.assertEqual(res["web_sources"][0]["published_date"], "2026-04-01")

    def test_club_placeholder_guardrail_preserves_replace_marker(self) -> None:
        with patch("chat_service.get_llm_status", return_value={"configured": True, "provider": "gemini", "model": "gemini-3.8-flash"}):
            # If LLM hallucinates a fake time and drops [REPLACE...], guardrail must restore CSV text
            with patch("chat_service.generate_reply", return_value=("The club meets Fridays at 5 PM.", None)):
                res = process_chat_message("When does the club meet?", self.retriever)
                self.assertEqual(res["mode"], "club_guide")
                self.assertIn("[REPLACE WITH VERIFIED", res["answer"])

    def test_general_knowledge_mode_with_mock_llm(self) -> None:
        with patch("chat_service.get_llm_status", return_value={"configured": True, "provider": "gemini", "model": "gemini-3.8-flash"}):
            with patch("chat_service.generate_reply", return_value=("Isekai is a subgenre where characters are transported to another world.", None)):
                res = process_chat_message("What does the word isekai mean?", self.retriever)
                self.assertEqual(res["mode"], "general_knowledge")
                self.assertTrue(res["llm_used"])
                self.assertFalse(res["web_search_used"])
                self.assertIn("not verified", res["mugen_note"].lower())

    def test_general_questions_with_weak_csv_overlap_go_to_llm_mode(self) -> None:
        with patch("chat_service.get_llm_status", return_value={"configured": True, "provider": "gemini", "model": "gemini-3.8-flash"}):
            with patch("chat_service.generate_reply", return_value=("Try Vinland Saga or Fullmetal Alchemist: Brotherhood!", None)):
                for query in [
                    "Recommend an anime like Attack on Titan",
                    "How do I register a domain name?",
                ]:
                    with self.subTest(query=query):
                        res = process_chat_message(query, self.retriever)
                        self.assertEqual(res["mode"], "general_knowledge")
                        self.assertTrue(res["llm_used"])


class TestHTTPServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _request_json(self, path: str, method: str = "GET", payload=None, session="test-sess"):
        data = None
        headers = {"X-Archive-Session": session}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(f"{self.base_url}{path}", data=data, method=method, headers=headers)
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_vercel_entrypoint_exports_basehttphandler_subclass(self) -> None:
        from api.index import handler

        self.assertTrue(issubclass(handler, BaseHTTPRequestHandler))

    def test_vercel_rewrite_path_resolution(self) -> None:
        status, health = self._request_json("/api/index.py?__path=api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        with urlopen(f"{self.base_url}/api/index.py?__path=", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Mugen", html)

    def test_homepage_and_knowledge_endpoints(self) -> None:
        with urlopen(f"{self.base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("Mugen", html)
            self.assertIn("Nightfall Archive", html)
            self.assertNotIn("Kizuna", html)

        status, knowledge = self._request_json("/api/knowledge")
        self.assertEqual(status, 200)
        self.assertEqual(knowledge["source_mode"], "default")
        self.assertGreaterEqual(knowledge["total_entries"], 16)
        self.assertIn("capabilities", knowledge)

    def test_ask_greeting_and_custom_csv_session_lifecycle(self) -> None:
        status, hi = self._request_json("/api/ask", method="POST", payload={"question": "hello"})
        self.assertEqual(status, 200)
        self.assertEqual(hi["mode"], "social")
        self.assertNotEqual(hi["answer"], FALLBACK_ANSWER)

        status, ans = self._request_json(
            "/api/ask", method="POST", payload={"question": "When is the next meeting?"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(ans["matched"])
        self.assertEqual(ans["source"]["category"], "meetings")

        # Invalid CSV upload should return HTTP 400 with helpful error
        bad_req = Request(
            f"{self.base_url}/api/upload-csv",
            data=json.dumps({"filename": "bad.csv", "csv_text": "foo,bar\n1,2"}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Archive-Session": "custom-sess",
            },
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(bad_req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        err_body = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertIn("Missing required column", err_body["error"])

        # Valid CSV upload replaces session knowledge without touching default session
        custom_csv = (
            "category,question,answer,keywords\n"
            "meetings,Where is the winter room?,Winter meetings are in Hall B.,winter,room,hall\n"
        )
        status, up = self._request_json(
            "/api/upload-csv",
            method="POST",
            payload={"filename": "winter_club.csv", "csv_text": custom_csv},
            session="custom-sess",
        )
        self.assertEqual(status, 200)
        self.assertEqual(up["source_mode"], "custom")
        self.assertEqual(up["total_entries"], 1)

        status, custom_ans = self._request_json(
            "/api/ask",
            method="POST",
            payload={"question": "Where is the winter room?"},
            session="custom-sess",
        )
        self.assertEqual(status, 200)
        self.assertTrue(custom_ans["matched"])
        self.assertIn("Hall B", custom_ans["answer"])

        # Reset returns default sample CSV
        status, reset = self._request_json(
            "/api/reset-csv", method="POST", payload={}, session="custom-sess"
        )
        self.assertEqual(status, 200)
        self.assertEqual(reset["source_mode"], "default")
        self.assertGreaterEqual(reset["total_entries"], 16)


if __name__ == "__main__":
    unittest.main()
