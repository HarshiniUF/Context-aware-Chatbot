"""Deterministic pre-flight hydrator for G, A, T, E with GDD phenology estimation."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from gate.adapters import (
    LLMClientAdapter,
    MarketToolAdapter,
    SoilToolAdapter,
    WeatherToolAdapter,
)
from gate.prompts import EXTRACTION_SYSTEM_PROMPT
from gate.schema import (
    ALLOWED_VALUES,
    EXTRACTABLE_SLOTS,
    DecisionType,
    FarmerProfile,
    FieldProfile,
    GATEState,
    RegionalProfile,
    Slot,
    utc_now,
)
from gate.store import FarmProfileStore

logger = logging.getLogger(__name__)


# CHANGED (bug fix): thresholds are now in °C GDD (base 10 °C, cap 30 °C), the unit the
# WeatherAdapter computes. The original values (120/480/780/1150/1550) were °F GDD
# (Corn Belt numbers), so °C input under-estimated the stage by ~1.8x. Values below are
# Iowa State corn stages (Abendroth et al. 2011, PMR 1009) converted °F -> °C (÷1.8):
#   VE 120°F→67, V6 475→264, V10 740→411, VT 1135→631, R2 1660→922, R6 2700→1500.
# They describe a ~110-day hybrid; tropical and early/late hybrids shift them, so the
# derived stage is an estimate the farmer can correct.
MAIZE_STAGE_GDD_C: list[tuple[float, str]] = [
    (67, "VE_emergence"),
    (264, "V4_early_vegetative"),  # V1-V5
    (411, "V6_to_V8_rapid_uptake"),  # V6-V9: rapid N uptake begins
    (631, "V10_to_V14_late_vegetative"),  # V10-V14 (missing in the original table)
    (922, "VT_R1_tasseling_silking"),  # VT-R1
    (1500, "R2_R5_grain_fill"),  # R2-R5 (was labelled R3_R5)
]


def estimate_maize_stage_from_gdd(accumulated_gdd: float) -> str:
    """GDD (°C, base 10) to maize stage, to avoid repeatedly asking the crop stage."""
    for upper, stage in MAIZE_STAGE_GDD_C:
        if accumulated_gdd < upper:
            return stage
    return "R6_physiological_maturity"


CROP_SYNONYMS = {"corn": "maize", "maize (corn)": "maize", "paddy": "rice"}


def validate_extracted_fields(
    fields: dict[str, Any], today: Any
) -> tuple[dict[str, Any], dict[str, str]]:
    """ADDED (bug 4 fix): deterministic check of LLM-extracted facts, whatever LLM is used.

    - only slots listed in ExtractedFacts may be set from chat (never soil or weather slots)
    - enumerated slots must use an allowed value ("Organic" -> "organic" is accepted,
      "Organic farming" is rejected), because boundary rules compare exact strings
    - planting_date must be a real YYYY-MM-DD date, not in the future
    Returns (accepted, rejected-with-reason).
    """
    accepted: dict[str, Any] = {}
    rejected: dict[str, str] = {}
    for name, value in (fields or {}).items():
        if value is None:
            continue
        if name not in EXTRACTABLE_SLOTS:
            rejected[name] = "not a slot the chat may set"
            continue
        if not isinstance(value, str) or not value.strip():
            rejected[name] = f"not a non-empty string: {value!r}"
            continue
        text = value.strip()
        if name in ALLOWED_VALUES:
            slug = re.sub(r"[\s\-]+", "_", text.lower())
            if slug not in ALLOWED_VALUES[name]:
                rejected[name] = f"{text!r} not in {list(ALLOWED_VALUES[name])}"
                continue
            accepted[name] = slug
        elif name == "planting_date":
            try:
                planted = datetime.strptime(text, "%Y-%m-%d").date()
            except ValueError:
                rejected[name] = f"{text!r} is not YYYY-MM-DD"
                continue
            if planted > today:
                rejected[name] = f"{text} is in the future"
                continue
            accepted[name] = text
        elif name == "crop_species":
            crop = text.lower()
            accepted[name] = CROP_SYNONYMS.get(crop, crop)
        else:
            accepted[name] = text
    return accepted, rejected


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
    conversation: list[dict[str, Any]] | None = None,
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
    # CHANGED (bug 2 fix): the recent conversation is passed along, so a message that only
    # answers the assistant's follow-up questions keeps the previous decision type.
    extraction = llm_client.extract_turn(
        EXTRACTION_SYSTEM_PROMPT, user_message, conversation=conversation or []
    )
    if extraction.decision_horizon:
        state.decision_horizon = Slot.populated(
            extraction.decision_horizon, source="user_chat", ttl_days=7, updated_at=now
        )

    previous_planting_date = state.planting_date.value if state.planting_date.is_fresh(now) else None

    # CHANGED (bug 4 fix): only allowed slots and values are accepted from chat extraction
    accepted, rejected = validate_extracted_fields(extraction.extracted_fields, today=now.date())
    if rejected:
        logger.warning("Dropped extracted facts that are not allowed: %s", rejected)

    for slot_name, val in accepted.items():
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
    # CHANGED (bug fix): also re-fetch when a planting date is known but GDD is not, or the
    # planting date changed this turn. Before, a planting date given after the first turn
    # never produced GDD (rain/outlook were still fresh), so crop stage was never derived.
    planting_val = state.planting_date.value if state.planting_date.is_fresh(now) else None
    planting_changed = planting_val is not None and planting_val != previous_planting_date
    if planting_changed:
        # GDD counted from the old date, and a stage derived from it, are no longer valid
        # (a stage the user stated is kept).
        state.accumulated_gdd = Slot(ttl_days=state.accumulated_gdd.ttl_days)
        if state.crop_growth_stage.source == "derived_gdd":
            state.crop_growth_stage = Slot(ttl_days=state.crop_growth_stage.ttl_days)
    if (
        not state.seasonal_outlook.is_fresh(now)
        or not state.short_term_rain_mm.is_fresh(now)
        or (planting_val is not None and not state.accumulated_gdd.is_fresh(now))
        or planting_changed
    ):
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
