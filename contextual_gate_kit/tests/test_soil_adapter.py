"""Offline tests for the real SoilAdapter (the project's soil tool is replaced by fakes)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gate.adapters import (
    MockWeatherTool,
    RuleBasedMockLLM,
    SoilAdapter,
    estimate_awc_mm_per_m,
    normalize_texture,
)
from gate.orchestrator import GateOrchestrator
from gate.store import FarmProfileStore

# Shapes copied from real soil_tool.get_soil_profile output (2026-12-11)
ISDA_GHANA = {  # iSDAsoil: no water limits
    "ok": True,
    "error": None,
    "by_depth": {
        "0-20": {
            "texture_class": "Sandy Loam",
            "sand_pct": 60,
            "silt_pct": 18,
            "clay_pct": 17,
            "organic_matter_pct_est": 1.72,
        }
    },
    "metadata": {"provider": "iSDAsoil v2 (iSDA Africa)"},
}
GHR_US = {  # eGHR fallback: measured water limits
    "ok": True,
    "error": None,
    "by_depth": {
        "0-20": {
            "texture_class": "Clay Loam",
            "sand_pct": 20.37,
            "silt_pct": 52.19,
            "clay_pct": 27.44,
            "organic_matter_pct_est": 1.65,
            "available_water_mm_per_m": 159.75,
        }
    },
    "metadata": {"provider": "eGHR global soil profiles"},
}


def fake_soil_fn(result):
    def soil_fn(lat, lon, **kwargs):
        return result

    return soil_fn


class TestNormalizeTexture(unittest.TestCase):
    def test_usda_names_become_slugs(self) -> None:
        self.assertEqual(normalize_texture("Sandy Loam"), "sandy_loam")
        self.assertEqual(normalize_texture("Loamy sand"), "loamy_sand")
        self.assertEqual(normalize_texture("Sandy Clay Loam"), "sandy_clay_loam")
        self.assertEqual(normalize_texture("silty-clay"), "silty_clay")

    def test_empty_values_become_none(self) -> None:
        self.assertIsNone(normalize_texture(None))
        self.assertIsNone(normalize_texture("  "))


class TestEstimateAwc(unittest.TestCase):
    def test_typical_loam_is_in_textbook_range(self) -> None:
        awc = estimate_awc_mm_per_m(40, 20, 2.5)
        self.assertTrue(120 <= awc <= 180, awc)

    def test_sand_holds_less_water_than_loam(self) -> None:
        self.assertLess(estimate_awc_mm_per_m(88, 5, 1.0), estimate_awc_mm_per_m(40, 20, 2.5))

    def test_missing_input_gives_none(self) -> None:
        self.assertIsNone(estimate_awc_mm_per_m(None, 20, 2.5))


class TestSoilAdapter(unittest.TestCase):
    def test_isda_output_is_normalized_and_awc_estimated(self) -> None:
        soil = SoilAdapter(soil_fn=fake_soil_fn(ISDA_GHANA)).get_soil_profile(6.84, -2.19)
        self.assertEqual(soil["texture"], "sandy_loam")
        self.assertEqual(soil["organic_matter_pct"], 1.72)
        self.assertIsNotNone(soil["awc_mm_per_m"])
        self.assertEqual(soil["awc_source"], "estimated_saxton_rawls_2006")

    def test_ghr_measured_awc_is_used_as_is(self) -> None:
        soil = SoilAdapter(soil_fn=fake_soil_fn(GHR_US)).get_soil_profile(40.7, -89.4)
        self.assertEqual(soil["texture"], "clay_loam")
        self.assertEqual(soil["awc_mm_per_m"], 159.8)
        self.assertEqual(soil["awc_source"], "soil_tool")

    def test_tool_error_returns_none_values(self) -> None:
        soil = SoilAdapter(soil_fn=fake_soil_fn({"ok": False, "error": "no data"})).get_soil_profile(0, 0)
        self.assertIsNone(soil["texture"])
        self.assertIsNone(soil["awc_mm_per_m"])
        self.assertEqual(soil["error"], "no data")

    def test_tool_exception_does_not_crash(self) -> None:
        def broken(lat, lon, **kwargs):
            raise RuntimeError("network down")

        soil = SoilAdapter(soil_fn=broken).get_soil_profile(0, 0)
        self.assertIsNone(soil["texture"])
        self.assertIn("network down", soil["error"])

    def test_requests_topsoil_without_slow_wrb_lookup(self) -> None:
        calls = []

        def recording(lat, lon, **kwargs):
            calls.append(kwargs)
            return ISDA_GHANA

        SoilAdapter(soil_fn=recording).get_soil_profile(6.84, -2.19)
        self.assertEqual(calls[0]["depths"], ["0-20"])
        self.assertFalse(calls[0]["include_soil_type"])


class TestSoilAdapterInPipeline(unittest.TestCase):
    """Bug 3: with raw names ("Sandy Loam") the G×T leaching rule never fired."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = FarmProfileStore(Path(self.tmpdir.name) / "farms.db")
        self.soil = SoilAdapter(soil_fn=fake_soil_fn(ISDA_GHANA))
        self.engine = GateOrchestrator(
            store=self.store,
            soil_tool=self.soil,
            weather_tool=MockWeatherTool(next_7d_precip_mm=40.0),
            llm_client=RuleBasedMockLLM(),
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def turn(self, message: str):
        return self.engine.handle_turn(
            farmer_id="f1", field_id="p1", region_id="r1", lat=6.84, lon=-2.19, user_message=message
        )

    def test_leaching_rule_fires_for_real_sandy_loam(self) -> None:
        res = self.turn("Should I apply nitrogen to my maize this week?")
        self.assertEqual(res.gate_state.soil_texture.value, "sandy_loam")
        self.assertIn("leaching_washout_block", {d.rule_id for d in res.boundary_directives})

    def test_soil_is_fetched_once_even_without_measured_awc(self) -> None:
        self.turn("Should I apply nitrogen to my maize this week?")
        self.turn("What about next week?")
        self.assertEqual(self.soil.call_count, 1)


if __name__ == "__main__":
    unittest.main()
