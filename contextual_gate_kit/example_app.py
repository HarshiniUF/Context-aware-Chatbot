"""Runnable demonstration of the 3-tier Contextual GATE pipeline."""

from pathlib import Path
import tempfile

from gate.adapters import MockMarketTool, MockSoilTool, MockWeatherTool, RuleBasedMockLLM
from gate.orchestrator import GateOrchestrator
from gate.store import FarmProfileStore


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "demo_farms.db"
        soil_tool = MockSoilTool()
        weather_tool = MockWeatherTool(next_7d_precip_mm=45.0, accumulated_gdd=350.0)  # °C GDD
        market_tool = MockMarketTool()

        engine = GateOrchestrator(
            store=FarmProfileStore(db_path),
            soil_tool=soil_tool,
            weather_tool=weather_tool,
            market_tool=market_tool,
            llm_client=RuleBasedMockLLM(),
        )

        print("=== TURN 1: Farmer A (bare question -> auto-hydrates G & T, stratifies A & E) ===")
        r1 = engine.handle_turn(
            farmer_id="farmer_amina",
            field_id="plot_north",
            region_id="district_01",
            lat=29.65,
            lon=-82.32,
            user_message="Should I apply nitrogen to my corn this week?",
        )
        print(r1.reply)
        print(f"Soil tool calls so far: {soil_tool.call_count}\n")

        print("=== TURN 2: Farmer A replies with constraints -> passive sync, zero repeat soil call ===")
        r2 = engine.handle_turn(
            farmer_id="farmer_amina",
            field_id="plot_north",
            region_id="district_01",
            lat=29.65,
            lon=-82.32,
            user_message=(
                "It's organic, planted 2026-04-01, manual tools only, zero cash right now, "
                "and I need to avoid extra weeding drudgery while protecting groundwater."
            ),
        )
        print(r2.reply)
        print(
            f"Soil tool calls (cached!): {soil_tool.call_count}, "
            f"Derived stage: {r2.gate_state.crop_growth_stage.value} "
            f"(source={r2.gate_state.crop_growth_stage.source})\n"
        )

        print("=== TURN 3: Extension worker switches to Farmer B (isolated profile!) ===")
        r3 = engine.handle_turn(
            farmer_id="farmer_carlos",
            field_id="plot_south",
            region_id="district_01",
            lat=29.66,
            lon=-82.31,
            user_message=(
                "Conventional maize at V6, I own the land and have a side-dress rig. "
                "Should I apply nitrogen this week?"
            ),
        )
        print(r3.reply)
        print(f"Farmer B regime: {r3.gate_state.production_regime.value} (zero leak from Farmer A!)")


if __name__ == "__main__":
    main()
