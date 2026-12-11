"""Automated anti-centroiding, TTL caching, and multi-farmer isolation tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gate.adapters import MockMarketTool, MockSoilTool, MockWeatherTool, RuleBasedMockLLM
from gate.orchestrator import GateOrchestrator
from gate.store import FarmProfileStore


class TestContextualGatePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_farms.db"
        self.store = FarmProfileStore(self.db_path)
        self.soil_tool = MockSoilTool()
        self.weather_tool = MockWeatherTool(next_7d_precip_mm=40.0, accumulated_gdd=350.0)  # CHANGED: °C GDD (was 620, a °F value)
        self.market_tool = MockMarketTool()
        self.engine = GateOrchestrator(
            store=self.store,
            soil_tool=self.soil_tool,
            weather_tool=self.weather_tool,
            market_tool=self.market_tool,
            llm_client=RuleBasedMockLLM(),
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_missing_slots_force_stratification_and_cap_questions(self) -> None:
        res = self.engine.handle_turn(
            farmer_id="f1",
            field_id="p1",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message="Should I apply nitrogen this week?",
        )
        self.assertEqual(res.gate_decision.mode, "stratify_and_elicit")
        self.assertLessEqual(len(res.gate_decision.elicitation_questions), 2)
        # G×T leaching rule still fires deterministically from soil + weather tools
        rule_ids = {d.rule_id for d in res.boundary_directives}
        self.assertIn("leaching_washout_block", rule_ids)

    def test_soil_ttl_caching_and_gdd_phenology_derivation(self) -> None:
        self.engine.handle_turn(
            farmer_id="f1",
            field_id="p1",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message="I planted corn on 2026-04-01. Any fertilizer advice?",
        )
        self.assertEqual(self.soil_tool.call_count, 1)

        # Second turn on same field reuses cached soil profile (zero extra soil API calls)
        res2 = self.engine.handle_turn(
            farmer_id="f1",
            field_id="p1",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message="What about nitrogen this week?",
        )
        self.assertEqual(self.soil_tool.call_count, 1)
        self.assertEqual(res2.gate_state.crop_growth_stage.source, "derived_gdd")
        self.assertEqual(res2.gate_state.crop_growth_stage.value, "V6_to_V8_rapid_uptake")

    def test_counterfactual_multi_farmer_isolation_and_boundaries(self) -> None:
        # Farmer A: organic, zero cash, drudgery-sensitive, manual only, landlord-dependent
        res_a = self.engine.handle_turn(
            farmer_id="farmer_a",
            field_id="field_a1",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message=(
                "Organic maize at V6, leased from landlord, manual tools, "
                "zero cash and no extra weeding drudgery. Nitrogen advice this week?"
            ),
        )
        rules_a = {d.rule_id for d in res_a.boundary_directives}
        self.assertIn("organic_input_only", rules_a)
        self.assertIn("zero_cash_constraint", rules_a)
        self.assertIn("prevent_labor_drudgery_shift", rules_a)
        self.assertIn("equipment_ceiling", rules_a)
        self.assertIn("tenure_horizon_alignment", rules_a)

        # Farmer B: conventional, owned land, side-dress rig -> zero leakage from Farmer A
        res_b = self.engine.handle_turn(
            farmer_id="farmer_b",
            field_id="field_b1",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message=(
                "Conventional maize at V6, owned land, side-dress rig. "
                "Nitrogen advice this week?"
            ),
        )
        rules_b = {d.rule_id for d in res_b.boundary_directives}
        self.assertNotIn("organic_input_only", rules_b)
        self.assertNotIn("zero_cash_constraint", rules_b)
        self.assertNotIn("prevent_labor_drudgery_shift", rules_b)
        self.assertEqual(res_b.gate_state.production_regime.value, "conventional")

    def test_cross_farmer_field_access_blocked(self) -> None:
        self.engine.handle_turn(
            farmer_id="farmer_a",
            field_id="shared_id_attempt",
            region_id="r1",
            lat=29.65,
            lon=-82.32,
            user_message="Organic corn fertilizer?",
        )
        with self.assertRaises(PermissionError):
            self.engine.handle_turn(
                farmer_id="farmer_b",
                field_id="shared_id_attempt",
                region_id="r1",
                lat=29.65,
                lon=-82.32,
                user_message="Corn fertilizer?",
            )


if __name__ == "__main__":
    unittest.main()
