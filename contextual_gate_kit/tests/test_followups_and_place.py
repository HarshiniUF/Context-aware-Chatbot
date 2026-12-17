"""ADDED: tests for (1) reusing earlier web results in follow-up answers and
(2) the place check (farmer names a different place than the saved field)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gate_chat  # noqa: E402
from gate.adapters import (  # noqa: E402
    MockPlaceChecker,
    MockSoilTool,
    MockWeatherTool,
    MockWebSearchTool,
    PlaceChecker,
    RuleBasedMockLLM,
)
from gate.orchestrator import GateOrchestrator, find_earlier_web_results  # noqa: E402
from gate.schema import TurnExtraction  # noqa: E402
from gate.store import FarmProfileStore  # noqa: E402

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def web(url="https://a.org/1", searched_at=None, question=None):
    out = {"ok": True, "queries": ["wheat sowing Uttar Pradesh India"],
           "results": [{"title": "Wheat guide", "url": url, "source": "a.org", "published": None,
                        "content": "Late sowing up to 25 December; use a higher seed rate."}]}
    if searched_at:
        out["searched_at"] = searched_at
    if question:
        out["for_question"] = question
    return out


def turn(decision_type, web_search=None, created_at=NOW.isoformat(), msg="q"):
    return {"created_at": created_at, "decision_type": decision_type, "mode": "stratify_and_elicit",
            "user_message": msg, "reply": "r", "web_search": web_search}


# ---------------------------------------------------------------------------
# Fix 1: earlier web results in follow-up turns
# ---------------------------------------------------------------------------


class TestFindEarlierWebResults(unittest.TestCase):
    def test_same_topic_follow_up_reuses_results(self) -> None:
        conv = [turn("planting_decision", web(), msg="How to sow wheat?"), turn("planting_decision")]
        out = find_earlier_web_results(conv, "planting_decision", None, NOW)
        self.assertEqual(out["for_question"], "How to sow wheat?")
        self.assertEqual(len(out["results"]), 1)

    def test_topic_change_stops_the_search_back(self) -> None:
        conv = [turn("planting_decision", web()), turn("pest_management")]
        self.assertIsNone(find_earlier_web_results(conv, "planting_decision", None, NOW))
        self.assertIsNone(find_earlier_web_results(conv[:1], "pest_management", None, NOW))

    def test_old_results_are_not_reused(self) -> None:
        old = (NOW - timedelta(hours=25)).isoformat()
        conv = [turn("market_and_policy", web(searched_at=old), created_at=old)]
        self.assertIsNone(find_earlier_web_results(conv, "market_and_policy", None, NOW))
        # age counts from the original search, even if the results were carried forward
        conv = [turn("market_and_policy", web(searched_at=old), created_at=NOW.isoformat())]
        self.assertIsNone(find_earlier_web_results(conv, "market_and_policy", None, NOW))

    def test_pages_already_in_this_turn_are_dropped(self) -> None:
        conv = [turn("planting_decision", web(url="https://a.org/1"))]
        self.assertIsNone(find_earlier_web_results(conv, "planting_decision", web(url="https://a.org/1"), NOW))
        out = find_earlier_web_results(conv, "planting_decision", web(url="https://b.org/2"), NOW)
        self.assertEqual(out["results"][0]["url"], "https://a.org/1")

    def test_original_question_and_naive_time_are_kept(self) -> None:
        naive = (NOW - timedelta(hours=1)).replace(tzinfo=None).isoformat()
        conv = [turn("planting_decision", web(searched_at=naive, question="original?"), msg="follow-up")]
        out = find_earlier_web_results(conv, "planting_decision", None, NOW)
        self.assertEqual(out["for_question"], "original?")


class ScriptedLLM(RuleBasedMockLLM):
    """Returns scripted extractions in order and records Pass-2 payloads."""

    def __init__(self, extractions):
        self.extractions = list(extractions)
        self.payloads: list[dict] = []

    def extract_turn(self, system_prompt, user_message, conversation=None, field_context=None):
        return self.extractions.pop(0)

    def generate_advisory(self, system_prompt, user_payload):
        self.payloads.append(json.loads(user_payload))
        return "advice"


class TestStoreWebColumn(unittest.TestCase):
    def test_old_database_gets_the_column(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.db"
            conn = sqlite3.connect(path)
            conn.execute("""CREATE TABLE conversation_turns (id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id TEXT NOT NULL, field_id TEXT NOT NULL, created_at TEXT NOT NULL,
                decision_type TEXT NOT NULL, mode TEXT NOT NULL, user_message TEXT NOT NULL,
                reply TEXT NOT NULL)""")
            conn.execute("INSERT INTO conversation_turns (farmer_id, field_id, created_at, decision_type,"
                         " mode, user_message, reply) VALUES ('f', 'p', 'x', 'general_agronomy', 'm', 'u', 'r')")
            conn.commit()
            conn.close()
            store = FarmProfileStore(path)
            self.assertIsNone(store.recent_turns("f", "p")[0]["web_search"])
            store.append_turn(farmer_id="f", field_id="p", decision_type="d", mode="m",
                              user_message="u2", reply="r2", web_search=web())
            store.append_turn(farmer_id="f", field_id="p", decision_type="d", mode="m",
                              user_message="u3", reply="r3", web_search={"ok": False, "results": []})
            turns = store.recent_turns("f", "p")
            self.assertEqual(turns[1]["web_search"]["results"][0]["url"], "https://a.org/1")
            self.assertIsNone(turns[2]["web_search"])  # failed searches are not stored
            store.close()


class TestFollowUpTurns(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "f.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def run_turns(self, extractions, web_tool=None):
        llm = ScriptedLLM(extractions)
        engine = GateOrchestrator(store=self.store, soil_tool=MockSoilTool(), weather_tool=MockWeatherTool(),
                                  llm_client=llm, web_tool=web_tool or MockWebSearchTool())
        results = [engine.handle_turn(farmer_id="f3", field_id="f3__main1", region_id="india_uttar_pradesh",
                                      lat=27.25, lon=80.75, user_message=f"message {i}",
                                      location_name="Uttar Pradesh, India")
                   for i in range(len(extractions))]
        return llm, results

    def test_follow_up_gets_earlier_results_until_topic_changes(self) -> None:
        search = TurnExtraction(decision_type="planting_decision", needs_web_search=True,
                                search_queries=["wheat sowing Uttar Pradesh India"])
        answer = TurnExtraction(decision_type="planting_decision", extracted_fields={"land_tenure": "owned"})
        other = TurnExtraction(decision_type="pest_management")
        llm, results = self.run_turns([search, answer, answer, other])

        self.assertIn("web_results", llm.payloads[0])
        self.assertNotIn("earlier_web_results", llm.payloads[0])
        for i in (1, 2):  # both follow-ups see the results found for "message 0"
            earlier = llm.payloads[i]["earlier_web_results"]
            self.assertEqual(earlier["for_question"], "message 0")
            self.assertEqual(len(earlier["results"]), 1)
            self.assertIsNotNone(results[i].earlier_web_results)
        self.assertNotIn("earlier_web_results", llm.payloads[3])  # new topic

    def test_a_new_search_on_the_same_page_is_not_duplicated(self) -> None:
        search = TurnExtraction(decision_type="market_and_policy", needs_web_search=True,
                                search_queries=["maize price Kitale Kenya"])
        llm, _ = self.run_turns([search, search])
        self.assertIn("web_results", llm.payloads[1])
        self.assertNotIn("earlier_web_results", llm.payloads[1])  # same page found again


class TestHistoryAndPruning(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tmpdir.name) / "h.db"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def add(self, store, n, field="p", web_search=None):
        for i in range(n):
            store.append_turn(farmer_id="f", field_id=field, decision_type="d", mode="m",
                              user_message=f"{field} q{i}", reply="r", web_search=web_search)

    def test_answers_use_the_last_ten_turns(self) -> None:
        store = FarmProfileStore(self.path)
        self.add(store, 12)
        llm = ScriptedLLM([TurnExtraction(decision_type="general_agronomy")])
        engine = GateOrchestrator(store=store, soil_tool=MockSoilTool(), weather_tool=MockWeatherTool(),
                                  llm_client=llm)
        engine.handle_turn(farmer_id="f", field_id="p", region_id="r", lat=1.0, lon=35.0,
                           user_message="I farm conventionally.")
        history = llm.payloads[0]["recent_conversation"]
        self.assertEqual(len(history), 10)
        self.assertEqual(history[0]["farmer"], "p q2")  # oldest of the last 10
        store.close()

    def test_only_the_newest_turns_are_kept_per_field(self) -> None:
        store = FarmProfileStore(self.path, keep_turns_per_field=5)
        self.add(store, 8, field="p")
        self.add(store, 2, field="other")
        rows = store.conn.execute(
            "SELECT user_message FROM conversation_turns WHERE field_id='p' ORDER BY id").fetchall()
        self.assertEqual([r[0] for r in rows], ["p q3", "p q4", "p q5", "p q6", "p q7"])
        self.assertEqual(len(store.recent_turns("f", "other", limit=50)), 2)  # other field untouched
        store.close()

    def test_old_web_results_are_cleared_but_turns_kept(self) -> None:
        store = FarmProfileStore(self.path)
        self.add(store, 1, web_search=web())
        old = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
        store.conn.execute("UPDATE conversation_turns SET created_at = ?", (old,))
        store.conn.commit()
        self.add(store, 1, web_search=web())  # appending prunes
        turns = store.recent_turns("f", "p")
        self.assertEqual(len(turns), 2)
        self.assertIsNone(turns[0]["web_search"])  # 30 h old: cleared
        self.assertIsNotNone(turns[1]["web_search"])  # new: kept
        store.close()


# ---------------------------------------------------------------------------
# Fix 2: place check
# ---------------------------------------------------------------------------

KITALE_FIELD = (1.016, 35.006, "Kitale, Trans Nzoia, Kenya")
UP_FIELD = (27.25, 80.75, "Uttar Pradesh, India")
PLACES = {
    "Kitale, Trans Nzoia, Kenya": {"found": True, "name": "Kitale, Trans Nzoia, Kenya", "latitude": 1.016,
                                   "longitude": 35.006, "country": "Kenya", "admin1": "Trans Nzoia",
                                   "precision": "city/town/village"},
    "Kitale, Kenya": {"found": True, "name": "Kitale, Trans Nzoia, Kenya", "latitude": 1.016,
                      "longitude": 35.006, "country": "Kenya", "admin1": "Trans Nzoia",
                      "precision": "city/town/village"},
    "Ejura, Ghana": {"found": True, "name": "Ejura, Ashanti, Ghana", "latitude": 7.38, "longitude": -1.36,
                     "country": "Ghana", "admin1": "Ashanti", "precision": "city/town/village"},
    "Uttar Pradesh, India": {"found": True, "name": "Uttar Pradesh, India", "latitude": 27.25,
                             "longitude": 80.75, "country": "India", "admin1": "Uttar Pradesh",
                             "precision": "state/province"},
    "Gorakhpur, Uttar Pradesh, India": {"found": True, "name": "Gorakhpur, Uttar Pradesh, India",
                                        "latitude": 26.76, "longitude": 83.37, "country": "India",
                                        "admin1": "Uttar Pradesh", "precision": "city/town/village"},
    "Bihar, India": {"found": True, "name": "Bihar, India", "latitude": 25.5, "longitude": 85.5,
                     "country": "India", "admin1": "Bihar", "precision": "state/province"},
    "Kenya": {"found": True, "name": "Kenya", "latitude": 0.5, "longitude": 37.9, "country": "Kenya",
              "admin1": None, "precision": "country"},
    "India": {"found": True, "name": "India", "latitude": 22.0, "longitude": 79.0, "country": "India",
              "admin1": None, "precision": "country"},
    "Springfield": {"found": True, "name": "Springfield, Illinois, United States", "latitude": 39.8,
                    "longitude": -89.6, "country": "United States", "admin1": "Illinois",
                    "precision": "city/town/village", "candidates": [
                        {"latitude": 39.8, "longitude": -89.6},
                        {"latitude": 37.2, "longitude": -93.3}]},
}


def fake_resolve(place):
    if place == "boom":
        raise ConnectionError("down")
    return PLACES.get(place, {"found": False, "error": f"No place named '{place}' was found."})


class TestPlaceChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.pc = PlaceChecker(resolve_fn=fake_resolve)

    def check(self, mentioned, field):
        lat, lon, name = field
        return self.pc.check(mentioned, lat, lon, location_name=name)

    def test_other_country_is_different(self) -> None:
        out = self.check("Ejura, Ghana", KITALE_FIELD)
        self.assertEqual(out["status"], "different")
        self.assertIn("another country", out["reason"])

    def test_same_town_is_same(self) -> None:
        self.assertEqual(self.check("Kitale, Kenya", KITALE_FIELD)["status"], "same")

    def test_states(self) -> None:
        self.assertEqual(self.check("Uttar Pradesh, India", UP_FIELD)["status"], "same")
        self.assertEqual(self.check("Bihar, India", UP_FIELD)["status"], "different")
        self.assertEqual(self.check("India", UP_FIELD)["status"], "same")

    def test_far_town_in_same_state_is_different(self) -> None:
        out = self.check("Gorakhpur, Uttar Pradesh, India", UP_FIELD)
        self.assertEqual(out["status"], "different")
        self.assertGreater(out["distance_km"], 200)

    def test_vague_area_is_looked_up_without_direction_words(self) -> None:
        out = self.check("Eastern Uttar Pradesh, India", KITALE_FIELD)
        self.assertEqual(out["status"], "different")
        self.assertEqual(out["looked_up_as"], "Uttar Pradesh, India")
        self.assertEqual(self.check("Eastern Uttar Pradesh, India", UP_FIELD)["status"], "same")
        # an unknown village falls back to its larger area
        out = self.check("Tinyvillage, Bihar, India", UP_FIELD)
        self.assertEqual((out["status"], out["looked_up_as"]), ("different", "Bihar, India"))

    def test_lookup_variants(self) -> None:
        from gate.adapters import place_lookup_variants
        self.assertEqual(place_lookup_variants("North-East Kitale, Kenya"),
                         ["North-East Kitale, Kenya", "Kitale, Kenya", "Kenya"])
        self.assertEqual(place_lookup_variants("Ejura"), ["Ejura"])

    def test_unknown_never_blocks(self) -> None:
        self.assertEqual(self.check("Nowhere-ville", KITALE_FIELD)["status"], "unknown")
        self.assertEqual(self.check("boom", KITALE_FIELD)["status"], "unknown")

    def test_field_without_saved_name_uses_distance(self) -> None:
        self.assertEqual(self.pc.check("Ejura, Ghana", 1.016, 35.006)["status"], "different")
        self.assertEqual(self.pc.check("Uttar Pradesh, India", 27.0, 81.0)["status"], "same")

    def test_any_nearby_candidate_counts_as_same(self) -> None:
        self.assertEqual(self.pc.check("Springfield", 37.25, -93.25)["status"], "same")


class TestPlaceCheckInOrchestrator(unittest.TestCase):
    MSG = "My farm is in Ejura, Ghana. I rent the land. Should I apply nitrogen?"

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "p.db")
        self.soil, self.weather = MockSoilTool(), MockWeatherTool()
        self.llm = ScriptedLLM([])
        self.llm.extract_turn = RuleBasedMockLLM.extract_turn.__get__(self.llm)  # real mock extraction
        self.checker = MockPlaceChecker()
        self.engine = GateOrchestrator(store=self.store, soil_tool=self.soil, weather_tool=self.weather,
                                       llm_client=self.llm, place_checker=self.checker)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def turn(self, msg, check_place=True):
        return self.engine.handle_turn(farmer_id="ama", field_id="ama__plot1", region_id="kenya_trans_nzoia",
                                       lat=1.016, lon=35.006, user_message=msg,
                                       location_name="Kitale, Kenya", check_place=check_place)

    def test_different_place_gives_no_advice_and_saves_nothing(self) -> None:
        res = self.turn(self.MSG)
        self.assertIsNotNone(res.place_mismatch)
        self.assertIn("Ejura", res.reply)
        self.assertIn("Kitale, Kenya", res.reply)
        self.assertEqual((self.soil.call_count, self.weather.call_count), (0, 0))
        self.assertEqual(self.llm.payloads, [])  # no advice generated
        self.assertIsNone(self.store.find_field("ama__plot1"))  # nothing saved
        self.assertEqual(self.store.recent_turns("ama", "ama__plot1"), [])

    def test_farmer_confirms_saved_field(self) -> None:
        res = self.turn(self.MSG, check_place=False)
        self.assertIsNone(res.place_mismatch)
        self.assertEqual(len(self.llm.payloads), 1)
        self.assertEqual(res.gate_state.land_tenure.value, "annual_lease")
        self.assertEqual(self.checker.calls, [])

    def test_same_place_and_no_place_answer_normally(self) -> None:
        self.assertIsNone(self.turn("My farm is in Kitale, Kenya. Should I apply nitrogen?").place_mismatch)
        self.assertEqual(self.checker.calls, ["Kitale, Kenya"])
        self.assertIsNone(self.turn("Should I apply nitrogen?").place_mismatch)
        self.assertEqual(len(self.checker.calls), 1)  # no place named -> no lookup

    def test_without_checker_kit_behaves_as_before(self) -> None:
        engine = GateOrchestrator(store=self.store, soil_tool=self.soil, weather_tool=self.weather,
                                  llm_client=self.llm)
        res = engine.handle_turn(farmer_id="ama", field_id="ama__plot1", region_id="r", lat=1.0, lon=35.0,
                                 user_message=self.MSG)
        self.assertIsNone(res.place_mismatch)
        self.assertIsNone(res.gate_state.place_check)


GHANA = {"found": True, "name": "Ejura, Ashanti, Ghana", "latitude": 7.38, "longitude": -1.36,
         "country": "Ghana", "admin1": "Ashanti", "ambiguous": False, "candidates": []}
KITALE = {"found": True, "name": "Kitale, Trans Nzoia, Kenya", "latitude": 1.016, "longitude": 35.006,
          "country": "Kenya", "admin1": "Trans Nzoia", "ambiguous": False, "candidates": []}


class TestGateChatPlaceMismatch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "c.db")
        self.engine = GateOrchestrator(store=self.store, soil_tool=MockSoilTool(), weather_tool=MockWeatherTool(),
                                       llm_client=RuleBasedMockLLM(),
                                       place_checker=MockPlaceChecker())
        self.out: list[str] = []

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def chat(self, inputs, interactive=True):
        inputs = list(inputs)
        places = {"Kitale, Kenya": KITALE, "Ejura, Ghana": GHANA}
        c = gate_chat.GateChat(self.engine, self.store, input_fn=lambda p: inputs.pop(0),
                               print_fn=lambda *a, **k: self.out.append(" ".join(map(str, a))),
                               resolve_fn=lambda p: places[p], interactive=interactive)
        c.open_field("ama", "plot1", "Kitale, Kenya")
        return c

    def test_open_new_field_and_ask_again(self) -> None:
        c = self.chat(["n", "ejura"])
        res = c.ask("My farm is in Ejura, Ghana. Should I apply nitrogen?")
        self.assertEqual(c.field_id, "ama__ejura")
        self.assertEqual(c.location_name, "Ejura, Ashanti, Ghana")
        self.assertIsNone(res.place_mismatch)  # asked again on the new field: same place
        self.assertAlmostEqual(c.location["latitude"], 7.38)
        self.assertEqual(self.store.find_field("ama__ejura").location_name, "Ejura, Ashanti, Ghana")
        self.assertIsNone(self.store.find_field("ama__plot1"))  # nothing saved on the Kitale field

    def test_answer_for_saved_field_anyway(self) -> None:
        c = self.chat(["s"])
        res = c.ask("My farm is in Ejura, Ghana. Should I apply nitrogen?")
        self.assertIsNone(res.place_mismatch)
        self.assertEqual(c.field_id, "ama__plot1")

    def test_non_interactive_only_warns(self) -> None:
        c = self.chat([], interactive=False)
        res = c.ask("My farm is in Ejura, Ghana. Should I apply nitrogen?")
        self.assertIsNotNone(res.place_mismatch)
        self.assertIn('--place "Ejura, Ghana"', "\n".join(self.out))


if __name__ == "__main__":
    unittest.main()
