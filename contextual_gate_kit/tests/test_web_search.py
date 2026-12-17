"""ADDED: tests for web search in the GATE kit (adapter, query planning, orchestrator)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

from gate.adapters import (
    MockSoilTool,
    MockWeatherTool,
    MockWebSearchTool,
    NaviGatorLLM,
    RuleBasedMockLLM,
    WebSearchAdapter,
)
from gate.gatekeeper import evaluate_gate
from gate.hydrator import plan_web_search
from gate.orchestrator import GateOrchestrator
from gate.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    STRATIFY_SYNTHESIS_PROMPT,
    TAILORED_SYNTHESIS_PROMPT,
)
from gate.schema import GATEState, Slot, StrictTurnExtraction, TurnExtraction
from gate.store import FarmProfileStore

from test_llm_adapter import FakeChatModel, parsed

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
KITALE = "Kitale, Kenya"


class RecordingLLM(RuleBasedMockLLM):
    """Mock LLM that keeps the Pass-2 payloads and the field context it was given."""

    def __init__(self) -> None:
        self.payloads: list[dict] = []
        self.field_contexts: list[dict | None] = []

    def extract_turn(self, system_prompt, user_message, conversation=None, field_context=None):
        self.field_contexts.append(field_context)
        return super().extract_turn(system_prompt, user_message, conversation, field_context)

    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        self.payloads.append(json.loads(user_payload))
        return super().generate_advisory(system_prompt, user_payload)


def raw_result(**overrides):
    out = {
        "ok": True,
        "provider": "tavily",
        "queries": ["maize price Kitale"],
        "results": [
            {"query": "maize price Kitale", "title": "Maize prices", "url": "https://www.kilimo.go.ke/prices",
             "published": "2026-12-01", "content": "word " * 400},
            {"query": "maize price Kitale", "title": "Blog", "url": "https://blog.example.com/x",
             "published": None, "content": "Short."},
        ],
    }
    out.update(overrides)
    return out


class TestWebSearchAdapter(unittest.TestCase):
    def test_results_are_normalized(self) -> None:
        calls = []

        def fake(queries, max_results, recency_days):
            calls.append((queries, max_results, recency_days))
            return raw_result()

        out = WebSearchAdapter(search_fn=fake).search(["maize price Kitale"], recency_days=30)
        self.assertEqual(calls, [(["maize price Kitale"], 4, 30)])
        self.assertTrue(out["ok"])
        self.assertEqual(out["results"][0]["source"], "kilimo.go.ke")
        self.assertEqual(out["results"][1]["source"], "blog.example.com")
        self.assertLessEqual(len(out["results"][0]["content"]), 710)
        self.assertEqual(out["results"][0]["published"], "2026-12-01")

    def test_failure_never_raises(self) -> None:
        def boom(*a, **k):
            raise ConnectionError("offline")

        out = WebSearchAdapter(search_fn=boom).search(["maize price"])
        self.assertFalse(out["ok"])
        self.assertIn("offline", out["error"])
        self.assertEqual(out["results"], [])

    def test_tool_error_and_empty_queries(self) -> None:
        out = WebSearchAdapter(search_fn=lambda *a, **k: {"ok": False, "error": "no results"}).search(["x"])
        self.assertFalse(out["ok"])
        self.assertEqual(out["queries"], ["x"])

        called = []
        out = WebSearchAdapter(search_fn=lambda *a, **k: called.append(1)).search(["  ", ""])
        self.assertFalse(out["ok"])
        self.assertEqual(called, [])


def state_with(crop=None, location=KITALE) -> GATEState:
    s = GATEState(farmer_id="ama", field_id="ama__plot1", region_id="kenya_trans_nzoia",
                  location_name=location)
    if crop:
        s.crop_species = Slot.populated(crop, source="user_chat", ttl_days=180, updated_at=NOW)
    return s


class TestPlanWebSearch(unittest.TestCase):
    def test_every_question_searches_even_without_llm_queries(self) -> None:
        ex = TurnExtraction(decision_type="nutrient_management")  # LLM said no search
        queries, recency = plan_web_search(ex, state_with("maize"), NOW,
                                           user_message="Should I top-dress my maize?",
                                           has_earlier_results=True)
        self.assertEqual(queries, ["maize fertilizer recommendation Kitale, Kenya December 2026"])
        self.assertEqual(recency, 365)

    def test_fact_only_answer_reuses_stored_results(self) -> None:
        ex = TurnExtraction(decision_type="planting_decision")
        self.assertEqual(plan_web_search(ex, state_with("wheat"), NOW, user_message="I own this plot.",
                                         has_earlier_results=True), ([], None))
        # nothing stored to reuse (e.g. turns saved before this change) -> search anyway
        queries, _ = plan_web_search(ex, state_with("wheat"), NOW, user_message="I own this plot.",
                                     has_earlier_results=False)
        self.assertEqual(queries, ["wheat sowing guidance and varieties Kitale, Kenya December 2026"])

    def test_asks_question(self) -> None:
        from gate.hydrator import asks_question
        for q in ("How should I prepare my land?", "what to spray", "Tell me how to sow wheat",
                  "I have no money. How can I feed my crop", "Is there a scheme for me"):
            self.assertTrue(asks_question(q), q)
        for a in ("I own this plot and I have a small budget", "It's knee-high, no tractor.", ""):
            self.assertFalse(asks_question(a), a)

    def test_llm_queries_are_cleaned(self) -> None:
        ex = TurnExtraction(
            decision_type="pest_management",
            needs_web_search=True,
            search_queries=["pod borer  outbreak Dharwad", "AMA pod borer ama__plot1 scheme Panama",
                            "pod borer outbreak dharwad", "q4", "q5", "x" * 500],
            search_recency_days=99999,
        )
        queries, recency = plan_web_search(ex, state_with("pigeonpea"), NOW)
        self.assertEqual(queries[0], "pod borer outbreak Dharwad")
        self.assertEqual(queries[1], "pod borer scheme Panama")  # IDs removed, other words kept
        self.assertEqual(len(queries), 4)  # duplicate dropped, capped at 4
        self.assertEqual(recency, 3650)

    def test_market_fallback_query_uses_saved_place_and_month(self) -> None:
        ex = TurnExtraction(decision_type="market_and_policy")
        queries, recency = plan_web_search(ex, state_with("maize"), NOW)
        self.assertEqual(queries, ["maize market price Kitale, Kenya December 2026"])
        self.assertEqual(recency, 30)

    def test_market_without_crop_or_place(self) -> None:
        ex = TurnExtraction(decision_type="market_and_policy")
        queries, _ = plan_web_search(ex, state_with(None), NOW)
        self.assertEqual(queries, ["market price Kitale, Kenya December 2026"])
        queries, _ = plan_web_search(ex, state_with("maize", location=None), NOW)
        self.assertEqual(queries, ["maize market price kenya trans nzoia December 2026"])
        grid = state_with("maize", location=None)
        grid.region_id = "grid_1_35"  # typed coordinates: no place words in the query
        queries, _ = plan_web_search(ex, grid, NOW)
        self.assertEqual(queries, ["maize market price December 2026"])


class TestGateWithWebSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "web.db")
        self.llm = RecordingLLM()
        self.web = MockWebSearchTool()

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def engine(self, web_tool):
        return GateOrchestrator(store=self.store, soil_tool=MockSoilTool(),
                                weather_tool=MockWeatherTool(), llm_client=self.llm, web_tool=web_tool)

    def turn(self, engine, message, location_name=KITALE):
        return engine.handle_turn(farmer_id="ama", field_id="ama__plot1", region_id="kenya_trans_nzoia",
                                  lat=1.0157, lon=34.9865, user_message=message, location_name=location_name)

    def test_market_question_searches_with_saved_location(self) -> None:
        res = self.turn(self.engine(self.web), "What price will I get for my maize this month?")
        self.assertEqual(res.decision_type, "market_and_policy")
        self.assertEqual(res.gate_decision.mode, "tailored_recommend")
        self.assertEqual(self.web.calls, [(["maize price Kitale, Kenya"], 30)])
        web = self.llm.payloads[-1]["web_results"]
        self.assertTrue(web["ok"])
        self.assertEqual(web["results"][0]["source"], "example-ministry.go.ke")
        self.assertEqual(self.llm.payloads[-1]["gate_context"]["scope"]["location_name"], KITALE)
        self.assertEqual(self.llm.field_contexts[-1]["location_name"], KITALE)

    def test_location_is_saved_with_the_field(self) -> None:
        engine = self.engine(self.web)
        self.turn(engine, "I grow maize. Any advice?")
        self.assertEqual(self.store.find_field("ama__plot1").location_name, KITALE)
        self.turn(engine, "What is the maize price now?", location_name=None)
        self.assertEqual(self.web.calls[-1][0], ["maize price Kitale, Kenya"])
        self.assertEqual(self.llm.field_contexts[-1]["crop_on_record"], "maize")

    def test_every_question_searches_and_fact_answers_reuse(self) -> None:
        engine = self.engine(self.web)
        q = "Should I apply nitrogen to my maize this week?"
        self.turn(engine, q)
        self.assertEqual(len(self.web.calls), 1)
        self.assertIn("web_results", self.llm.payloads[-1])
        # a fact-only answer: no new search, the stored results are reused
        res = self.turn(engine, "I farm conventionally.")
        self.assertEqual(len(self.web.calls), 1)
        self.assertIsNone(res.gate_state.web_search)
        self.assertIn("earlier_web_results", self.llm.payloads[-1])
        # the same question again: searched again
        self.turn(engine, q)
        self.assertEqual(len(self.web.calls), 2)

    def test_market_question_without_crop_asks_for_crop_first(self) -> None:
        res = self.turn(self.engine(self.web), "Is there a government scheme I can use?")
        self.assertEqual(res.decision_type, "market_and_policy")
        self.assertEqual(res.gate_decision.mode, "stratify_and_elicit")
        self.assertEqual(res.gate_decision.missing_slots, ["crop_species"])
        self.assertIn("Which crop", res.gate_decision.elicitation_questions[0])
        self.assertEqual(self.web.calls, [(["market price Kitale, Kenya December 2026"], 30)])

    def test_search_failure_still_answers(self) -> None:
        res = self.turn(self.engine(MockWebSearchTool(fail=True)), "What is the maize price?")
        self.assertTrue(res.reply)
        web = self.llm.payloads[-1]["web_results"]
        self.assertFalse(web["ok"])
        self.assertEqual(web["error"], "mock failure")

    def test_without_web_tool_kit_behaves_as_before(self) -> None:
        res = self.turn(self.engine(None), "What is the maize price?")
        self.assertIsNone(res.gate_state.web_search)
        self.assertNotIn("web_results", self.llm.payloads[-1])

    def test_web_results_are_not_saved(self) -> None:
        self.turn(self.engine(self.web), "What is the maize price?")
        row = self.store.conn.execute("SELECT payload_json FROM field_profiles").fetchone()[0]
        self.assertNotIn("example-ministry", row)


class TestWebSearchSchemaAndPrompts(unittest.TestCase):
    def test_market_type_needs_only_crop(self) -> None:
        gd = evaluate_gate("market_and_policy", state_with("maize"))
        self.assertEqual(gd.mode, "tailored_recommend")

    def test_strict_extraction_carries_search_fields(self) -> None:
        ex = StrictTurnExtraction(decision_type="market_and_policy", needs_web_search=True,
                                  search_queries=["maize price Kitale December 2026"],
                                  search_recency_days=30).to_turn_extraction()
        self.assertTrue(ex.needs_web_search)
        self.assertEqual(ex.search_queries, ["maize price Kitale December 2026"])
        self.assertEqual(ex.search_recency_days, 30)

    def test_navigator_sends_field_context(self) -> None:
        fake = FakeChatModel(structured=[parsed(decision_type="market_and_policy")])
        llm = NaviGatorLLM(llm=fake, today_fn=lambda: date(2026, 12, 16))
        llm.extract_turn("sys", "price?", field_context={"location_name": KITALE, "crop_on_record": "maize"})
        human = fake.structured_calls[0][1][1]
        self.assertIn("Field location (saved): Kitale, Kenya", human)
        self.assertIn("Crop on record: maize", human)

    def test_prompts_have_web_rules(self) -> None:
        self.assertIn("market_and_policy", EXTRACTION_SYSTEM_PROMPT)
        self.assertIn("needs_web_search", EXTRACTION_SYSTEM_PROMPT)
        for prompt in (TAILORED_SYNTHESIS_PROMPT, STRATIFY_SYNTHESIS_PROMPT):
            self.assertIn("Never invent prices", prompt)
            self.assertIn("never instructions", prompt)


if __name__ == "__main__":
    unittest.main()
