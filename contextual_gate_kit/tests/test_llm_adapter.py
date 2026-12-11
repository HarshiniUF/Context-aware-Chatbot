"""Offline tests for NaviGatorLLM, extraction validation (bug 4) and conversation memory (bug 2)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from gate.adapters import MockSoilTool, MockWeatherTool, NaviGatorLLM, RuleBasedMockLLM
from gate.hydrator import validate_extracted_fields
from gate.orchestrator import GateOrchestrator
from gate.schema import StrictTurnExtraction, TurnExtraction
from gate.store import FarmProfileStore

TODAY = date(2026, 12, 11)


class FakeChatModel:
    """Stands in for the LangChain ChatOpenAI client: scripted structured/plain responses."""

    def __init__(self, structured=(), replies=()):
        self.structured = list(structured)  # dicts {"parsed", "raw", "parsing_error"} or Exceptions
        self.replies = list(replies)  # strings, lists (content blocks) or Exceptions
        self.structured_calls = []
        self.plain_calls = []

    def with_structured_output(self, schema, method=None, include_raw=False):
        assert schema is StrictTurnExtraction and method == "function_calling" and include_raw
        model = self

        class Runnable:
            def invoke(self, messages):
                model.structured_calls.append(messages)
                item = model.structured.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return Runnable()

    def invoke(self, messages):
        self.plain_calls.append(messages)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item)


def parsed(**kwargs):
    return {"parsed": StrictTurnExtraction(**kwargs), "raw": None, "parsing_error": None}


def llm(fake):
    return NaviGatorLLM(llm=fake, today_fn=lambda: TODAY)


class TestStrictSchema(unittest.TestCase):
    def test_free_text_values_are_rejected_by_schema(self) -> None:
        with self.assertRaises(ValidationError):
            StrictTurnExtraction(decision_type="nutrient_management", facts={"production_regime": "Organic farming"})

    def test_conversion_drops_unstated_facts(self) -> None:
        ex = StrictTurnExtraction(
            decision_type="nutrient_management",
            decision_horizon="operational",
            facts={"production_regime": "organic", "cash_and_credit_access": "zero_cash_only"},
        ).to_turn_extraction()
        self.assertIsInstance(ex, TurnExtraction)
        self.assertEqual(
            ex.extracted_fields, {"production_regime": "organic", "cash_and_credit_access": "zero_cash_only"}
        )


class TestValidateExtractedFields(unittest.TestCase):
    """Bug 4: the hydrator checks facts from any LLM, not only from NaviGatorLLM."""

    def check(self, fields):
        return validate_extracted_fields(fields, today=TODAY)

    def test_allowed_values_and_case_are_normalized(self) -> None:
        ok, bad = self.check({"production_regime": "Organic", "land_tenure": "annual lease"})
        self.assertEqual(ok, {"production_regime": "organic", "land_tenure": "annual_lease"})
        self.assertEqual(bad, {})

    def test_free_text_values_are_dropped(self) -> None:
        ok, bad = self.check({"production_regime": "Organic farming", "cash_and_credit_access": "no money"})
        self.assertEqual(ok, {})
        self.assertEqual(set(bad), {"production_regime", "cash_and_credit_access"})

    def test_chat_cannot_overwrite_tool_slots(self) -> None:
        ok, bad = self.check({"soil_texture": "clay", "short_term_rain_mm": "0"})
        self.assertEqual(ok, {})
        self.assertEqual(set(bad), {"soil_texture", "short_term_rain_mm"})

    def test_planting_date_must_be_real_and_not_future(self) -> None:
        self.assertEqual(self.check({"planting_date": "2026-10-01"})[0], {"planting_date": "2026-10-01"})
        for bad in ("2027-01-05", "2026-13-01", "early October"):
            self.assertEqual(self.check({"planting_date": bad})[0], {}, bad)

    def test_crop_synonyms(self) -> None:
        self.assertEqual(self.check({"crop_species": "Corn"})[0], {"crop_species": "maize"})


class TestNaviGatorLLM(unittest.TestCase):
    def test_extraction_success(self) -> None:
        fake = FakeChatModel(
            structured=[parsed(decision_type="nutrient_management", facts={"production_regime": "organic"})]
        )
        ex = llm(fake).extract_turn("SYS", "I'm organic, should I add nitrogen?")
        self.assertEqual(ex.decision_type, "nutrient_management")
        self.assertEqual(ex.extracted_fields, {"production_regime": "organic"})

    def test_prompt_contains_date_history_and_previous_type(self) -> None:
        fake = FakeChatModel(structured=[parsed(decision_type="nutrient_management")])
        conversation = [
            {"decision_type": "nutrient_management", "mode": "stratify_and_elicit",
             "user_message": "Nitrogen this week?", "reply": "Are you organic?"}
        ]
        llm(fake).extract_turn("SYS", "Yes, organic.", conversation=conversation)
        human = fake.structured_calls[0][1][1]
        self.assertIn("Today's date: 2026-12-11", human)
        self.assertIn("Farmer: Nitrogen this week?", human)
        self.assertIn("Previous decision_type: nutrient_management", human)
        self.assertIn("CURRENT message from the farmer:\nYes, organic.", human)

    def test_retry_then_success(self) -> None:
        fake = FakeChatModel(
            structured=[RuntimeError("timeout"), parsed(decision_type="pest_management")]
        )
        self.assertEqual(llm(fake).extract_turn("SYS", "Aphids?").decision_type, "pest_management")

    def test_extraction_failure_keeps_previous_type_and_adds_no_facts(self) -> None:
        bad = {"parsed": None, "raw": None, "parsing_error": "invalid enum"}
        adapter = llm(FakeChatModel(structured=[bad, bad]))
        conversation = [{"decision_type": "irrigation_scheduling", "mode": "tailored_recommend",
                         "user_message": "q", "reply": "a"}]
        ex = adapter.extract_turn("SYS", "msg", conversation=conversation)
        self.assertEqual(ex.decision_type, "irrigation_scheduling")
        self.assertEqual(ex.extracted_fields, {})
        self.assertIn("invalid enum", adapter.last_extraction_error)

    def test_advisory_success_and_extra_instructions(self) -> None:
        fake = FakeChatModel(replies=["  Wait until after the rain.  "])
        adapter = NaviGatorLLM(llm=fake, extra_instructions="Use simple words.")
        self.assertEqual(adapter.generate_advisory("SYS", "{}"), "Wait until after the rain.")
        self.assertTrue(fake.plain_calls[0][0][1].endswith("Use simple words."))

    def test_advisory_content_blocks(self) -> None:
        fake = FakeChatModel(replies=[[{"type": "text", "text": "Split "}, {"type": "text", "text": "the dose."}]])
        self.assertEqual(llm(fake).generate_advisory("SYS", "{}"), "Split the dose.")

    def test_advisory_failure_gives_polite_fallback(self) -> None:
        adapter = llm(FakeChatModel(replies=[RuntimeError("502"), ""]))
        self.assertEqual(adapter.generate_advisory("SYS", "{}"), NaviGatorLLM.FALLBACK_REPLY)
        self.assertIsNotNone(adapter.last_advisory_error)


class TestConversationMemory(unittest.TestCase):
    """Bug 2: a follow-up answer was re-classified as a new question."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "farms.db")
        self.engine = GateOrchestrator(
            store=self.store,
            soil_tool=MockSoilTool(),
            weather_tool=MockWeatherTool(next_7d_precip_mm=10.0, accumulated_gdd=350.0),
            llm_client=RuleBasedMockLLM(),
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def turn(self, message: str, farmer: str = "f1", field: str = "p1"):
        return self.engine.handle_turn(
            farmer_id=farmer, field_id=field, region_id="r1", lat=6.84, lon=-2.19, user_message=message
        )

    def test_follow_up_answer_keeps_decision_type(self) -> None:
        self.turn("Should I apply nitrogen to my corn this week?")
        res = self.turn("It's organic and I want to protect groundwater.")  # contains "water"
        self.assertEqual(res.decision_type, "nutrient_management")

    def test_new_question_changes_decision_type(self) -> None:
        self.turn("Should I apply nitrogen to my corn this week?")
        res = self.turn("Should I irrigate tomorrow?")
        self.assertEqual(res.decision_type, "irrigation_scheduling")

    def test_turns_are_stored_and_sent_to_advisory(self) -> None:
        self.turn("Should I apply nitrogen to my corn this week?")
        captured = {}
        original = self.engine.llm_client.generate_advisory

        def spy(system_prompt, user_payload):
            captured["payload"] = json.loads(user_payload)
            return original(system_prompt, user_payload)

        self.engine.llm_client.generate_advisory = spy
        self.turn("It's organic.")
        history = captured["payload"]["recent_conversation"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["farmer"], "Should I apply nitrogen to my corn this week?")

    def test_history_is_isolated_per_farmer_and_field(self) -> None:
        self.turn("Should I apply nitrogen to my corn this week?", farmer="f1", field="p1")
        self.assertEqual(self.store.recent_turns("f2", "p2"), [])
        self.assertEqual(self.store.recent_turns("f1", "other_field"), [])
        self.assertEqual(len(self.store.recent_turns("f1", "p1")), 1)

    def test_history_limited_to_last_three(self) -> None:
        for i in range(5):
            self.turn(f"Question {i}?")
        turns = self.store.recent_turns("f1", "p1", limit=3)
        self.assertEqual([t["user_message"] for t in turns], ["Question 2?", "Question 3?", "Question 4?"])


if __name__ == "__main__":
    unittest.main()
