"""Offline tests for gate_chat.py (project root) using the kit's mock tools and fake input."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gate_chat  # noqa: E402
from gate.adapters import MockSoilTool, MockWeatherTool, RuleBasedMockLLM  # noqa: E402
from gate.orchestrator import GateOrchestrator  # noqa: E402
from gate.store import FarmProfileStore  # noqa: E402

TECHIMAN = {"found": True, "name": "Techiman, Bono East, Ghana", "latitude": 7.59, "longitude": -1.94,
            "country": "Ghana", "admin1": "Bono East", "ambiguous": False, "candidates": []}
AMBIGUOUS = {
    "found": True, "name": "Kitale, Trans Nzoia, Kenya", "latitude": 1.02, "longitude": 35.0,
    "country": "Kenya", "admin1": "Trans Nzoia", "ambiguous": True,
    "candidates": [
        {"name": "Kitale, Trans Nzoia, Kenya", "latitude": 1.02, "longitude": 35.0,
         "country": "Kenya", "admin1": "Trans Nzoia"},
        {"name": "Kitale, Other, Tanzania", "latitude": -6.0, "longitude": 35.0,
         "country": "Tanzania", "admin1": "Other"},
    ],
}


class Harness:
    def __init__(self, inputs=(), resolve_results=None, interactive=True):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "farms.db")
        self.soil = MockSoilTool()
        self.engine = GateOrchestrator(
            store=self.store, soil_tool=self.soil,
            weather_tool=MockWeatherTool(next_7d_precip_mm=10.0, accumulated_gdd=350.0),
            llm_client=RuleBasedMockLLM(),
        )
        self.inputs = list(inputs)
        self.output: list[str] = []
        self.resolve_calls: list[str] = []
        results = dict(resolve_results or {})

        def resolve(place):
            self.resolve_calls.append(place)
            return results.get(place, {"found": False, "error": "not found"})

        self.chat = gate_chat.GateChat(
            self.engine, self.store, input_fn=self._input, print_fn=self._print,
            resolve_fn=resolve, interactive=interactive,
        )

    def _input(self, prompt):
        if not self.inputs:
            raise EOFError
        return self.inputs.pop(0)

    def _print(self, *args, **kwargs):
        self.output.append(" ".join(str(a) for a in args))

    def text(self):
        return "\n".join(self.output)

    def close(self):
        self.store.close()
        self.tmpdir.cleanup()


class TestHelpers(unittest.TestCase):
    def test_slug_and_field_id(self) -> None:
        self.assertEqual(gate_chat.slug("  Ama Mensah! "), "ama_mensah")
        self.assertEqual(gate_chat.make_field_id("Ama", "North Plot"), "ama__north_plot")

    def test_region_id(self) -> None:
        self.assertEqual(gate_chat.region_id_for(TECHIMAN), "ghana_bono_east")
        self.assertEqual(gate_chat.region_id_for({"latitude": 6.84, "longitude": -2.19}), "grid_7_-2")


class TestLocation(unittest.TestCase):
    def test_ambiguous_place_lets_user_pick(self) -> None:
        h = Harness(inputs=["Kitale", "2"], resolve_results={"Kitale": AMBIGUOUS})
        loc = h.chat.choose_location()
        self.assertEqual(loc["country"], "Tanzania")
        h.close()

    def test_unknown_place_asks_again(self) -> None:
        h = Harness(inputs=["Atlantis", "Techiman"], resolve_results={"Techiman": TECHIMAN})
        self.assertEqual(h.chat.choose_location()["name"], TECHIMAN["name"])
        self.assertIn("Could not find that place", h.text())
        h.close()

    def test_non_interactive_without_place_uses_default_farm(self) -> None:
        h = Harness(interactive=False)
        loc = h.chat.choose_location()
        self.assertEqual(loc["name"], "Kitale, Kenya")
        self.assertEqual(h.resolve_calls, [])
        h.close()


class TestFieldsAndTurns(unittest.TestCase):
    def test_returning_field_reuses_saved_location(self) -> None:
        h = Harness(resolve_results={"Techiman": TECHIMAN})
        h.chat.open_field("Ama", "north", place="Techiman")
        h.chat.ask("Should I apply nitrogen to my maize this week?")
        h.chat.open_field("Ama", "north")  # no place given, no lookup needed
        self.assertEqual(h.resolve_calls, ["Techiman"])
        self.assertEqual(h.chat.location["latitude"], 7.59)
        self.assertEqual(h.chat.region_id, "ghana_bono_east")
        self.assertIn("Welcome back", h.text())
        h.close()

    def test_two_farmers_same_field_name_are_separate(self) -> None:
        h = Harness(resolve_results={"Techiman": TECHIMAN})
        h.chat.open_field("Ama", "north", place="Techiman")
        h.chat.ask("It's organic maize. Nitrogen this week?")
        h.chat.open_field("Kofi", "north", place="Techiman")  # would be PermissionError with raw ids
        res = h.chat.ask("Conventional maize. Nitrogen this week?")
        self.assertEqual(res.gate_state.production_regime.value, "conventional")
        self.assertEqual(h.store.recent_turns("kofi", "kofi__north")[0]["user_message"],
                         "Conventional maize. Nitrogen this week?")
        h.close()

    def test_chat_loop_commands(self) -> None:
        h = Harness(
            inputs=["Ama", "north", "Techiman",  # setup
                    "/profile", "Should I apply nitrogen to my maize this week?", "/debug",
                    "It's organic.", "/profile", "quit"],
            resolve_results={"Techiman": TECHIMAN},
        )
        self.assertTrue(h.chat.setup())
        h.chat.run()
        out = h.text()
        self.assertIn("Nothing is known about this field yet.", out)
        self.assertIn("[MODE:", out)  # mock LLM reply printed
        self.assertIn("[debug] decision=nutrient_management", out)
        self.assertIn("production_regime: organic  (user_chat)", out)
        self.assertEqual(h.soil.call_count, 1)
        h.close()


if __name__ == "__main__":
    unittest.main()
