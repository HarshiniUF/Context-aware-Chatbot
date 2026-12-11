"""Deterministic pre-flight hydrator for G, A, T, E with GDD phenology estimation."""

from __future__ import annotations

from gate.adapters import (
    LLMClientAdapter,
    MarketToolAdapter,
    SoilToolAdapter,
    WeatherToolAdapter,
)
from gate.prompts import EXTRACTION_SYSTEM_PROMPT
from gate.schema import (
    DecisionType,
    FarmerProfile,
    FieldProfile,
    GATEState,
    RegionalProfile,
    Slot,
    utc_now,
)
from gate.store import FarmProfileStore


def estimate_maize_stage_from_gdd(accumulated_gdd: float) -> str:
    """Simple GDD-to-phenology estimator (base 10C) to avoid repeatedly asking crop stage."""
    if accumulated_gdd < 120:
        return "VE_emergence"
    if accumulated_gdd < 480:
        return "V4_early_vegetative"
    if accumulated_gdd < 780:
        return "V6_to_V8_rapid_uptake"
    if accumulated_gdd < 1150:
        return "VT_R1_tasseling_silking"
    if accumulated_gdd < 1550:
        return "R3_R5_grain_fill"
    return "R6_physiological_maturity"


def hydrate_turn(
    *,
    farmer_id: str,
    field_id: str,
    region_id: str,
    lat: float,
    lon: float,
    user_message: str,
    store: FarmProfileStore,
    soil_tool: SoilToolAdapter,
    weather_tool: WeatherToolAdapter,
    llm_client: LLMClientAdapter,
    market_tool: MarketToolAdapter | None = None,
) -> tuple[DecisionType, GATEState, RegionalProfile, FarmerProfile, FieldProfile]:
    """Deterministically hydrate GATEState from 3-tier DB, chat extraction, and external tools."""
    now = utc_now()

    # 1. Load isolated 3-tier profiles
    region = store.load_region(region_id)
    farmer = store.load_farmer(farmer_id)
    field = store.load_field(
        farmer_id=farmer_id,
        field_id=field_id,
        region_id=region_id,
        lat=lat,
        lon=lon,
    )
    state = store.merge_to_gate_state(region, farmer, field)

    # 2. Pass 1: Classify decision type & passively extract newly stated user facts
    extraction = llm_client.extract_turn(EXTRACTION_SYSTEM_PROMPT, user_message)
    if extraction.decision_horizon:
        state.decision_horizon = Slot.populated(
            extraction.decision_horizon, source="user_chat", ttl_days=7, updated_at=now
        )

    for slot_name, val in extraction.extracted_fields.items():
        if val is not None and hasattr(state, slot_name):
            existing: Slot = getattr(state, slot_name)
            setattr(
                state,
                slot_name,
                Slot.populated(
                    value=val,
                    source="user_chat",
                    ttl_days=existing.ttl_days,
                    updated_at=now,
                ),
            )

    # 3. Deterministic Soil Tool Hydration (long TTL -> cached after first fetch)
    if not state.soil_texture.is_fresh(now) or not state.available_water_cap.is_fresh(now):
        soil = soil_tool.get_soil_profile(lat=lat, lon=lon)
        state.soil_texture = Slot.populated(
            soil.get("texture"), source="soil_tool", ttl_days=1825, updated_at=now
        )
        state.available_water_cap = Slot.populated(
            soil.get("awc_mm_per_m"), source="soil_tool", ttl_days=1825, updated_at=now
        )
        if soil.get("organic_matter_pct") is not None:
            state.soil_organic_matter = Slot.populated(
                soil["organic_matter_pct"],
                source="soil_tool",
                ttl_days=1825,
                updated_at=now,
            )

    # 4. Deterministic Seasonal Weather Tool Hydration (short TTL -> always fresh)
    if not state.seasonal_outlook.is_fresh(now) or not state.short_term_rain_mm.is_fresh(now):
        planting_val = state.planting_date.value if state.planting_date.is_fresh(now) else None
        wx = weather_tool.get_seasonal_weather(lat=lat, lon=lon, planting_date=planting_val)
        state.seasonal_outlook = Slot.populated(
            wx.get("seasonal_summary"), source="weather_tool", ttl_days=7, updated_at=now
        )
        state.short_term_rain_mm = Slot.populated(
            wx.get("next_7d_precip_mm"), source="weather_tool", ttl_days=1, updated_at=now
        )
        if wx.get("accumulated_gdd") is not None:
            state.accumulated_gdd = Slot.populated(
                wx["accumulated_gdd"], source="weather_tool", ttl_days=1, updated_at=now
            )

    # 5. Auto-derive crop phenology from GDD if growth stage is unknown (reduces fatigue)
    if (
        not state.crop_growth_stage.is_fresh(now)
        and state.crop_species.is_fresh(now)
        and state.crop_species.value in ("maize", "corn")
        and state.accumulated_gdd.is_fresh(now)
    ):
        derived_stage = estimate_maize_stage_from_gdd(float(state.accumulated_gdd.value))
        state.crop_growth_stage = Slot.populated(
            derived_stage, source="derived_gdd", ttl_days=7, updated_at=now
        )

    # 6. Optional Regional Market Tool Hydration (shared regional cache)
    if market_tool is not None and not state.local_input_prices.is_fresh(now):
        prices = market_tool.get_regional_prices(region_id)
        state.local_input_prices = Slot.populated(
            prices, source="market_tool", ttl_days=14, updated_at=now
        )

    return extraction.decision_type, state, region, farmer, field
