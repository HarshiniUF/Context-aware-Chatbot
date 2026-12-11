"""Adapter interfaces to plug in your existing soil, weather, market, and LLM tools.

Replace the mock adapters below with thin wrappers around your actual tool functions
without rewriting your existing tool modules.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from gate.schema import TurnExtraction


class SoilToolAdapter(Protocol):
    def get_soil_profile(self, lat: float, lon: float) -> dict[str, Any]:
        """Return normalized keys: texture, awc_mm_per_m, organic_matter_pct."""
        ...


class WeatherToolAdapter(Protocol):
    def get_seasonal_weather(
        self, lat: float, lon: float, planting_date: str | None = None
    ) -> dict[str, Any]:
        """Return normalized keys: seasonal_summary, next_7d_precip_mm, accumulated_gdd."""
        ...


class MarketToolAdapter(Protocol):
    def get_regional_prices(self, region_id: str) -> dict[str, Any]:
        """Return normalized regional input price summary."""
        ...


class LLMClientAdapter(Protocol):
    def extract_turn(self, system_prompt: str, user_message: str) -> TurnExtraction:
        """Pass 1: Structured JSON extraction of decision_type and newly stated facts."""
        ...

    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        """Pass 2: Generate final advice strictly obeying locked mode and directives."""
        ...


# ---------------------------------------------------------------------------
# Mock / Reference Adapters (runnable out-of-the-box; swap with your real tools)
# ---------------------------------------------------------------------------


class MockSoilTool:
    """Reference soil tool adapter that counts calls to verify TTL caching."""

    def __init__(self, profiles_by_coord: dict[tuple[float, float], dict[str, Any]] | None = None):
        self.call_count = 0
        self.profiles_by_coord = profiles_by_coord or {}

    def get_soil_profile(self, lat: float, lon: float) -> dict[str, Any]:
        self.call_count += 1
        key = (round(lat, 2), round(lon, 2))
        if key in self.profiles_by_coord:
            return self.profiles_by_coord[key]
        # Default sandy soil profile for demo
        return {
            "texture": "loamy_sand",
            "awc_mm_per_m": 85.0,
            "organic_matter_pct": 1.2,
        }


class MockWeatherTool:
    """Reference seasonal weather tool adapter."""

    def __init__(self, next_7d_precip_mm: float = 42.0, accumulated_gdd: float = 680.0):
        self.call_count = 0
        self.next_7d_precip_mm = next_7d_precip_mm
        self.accumulated_gdd = accumulated_gdd

    def get_seasonal_weather(
        self, lat: float, lon: float, planting_date: str | None = None
    ) -> dict[str, Any]:
        self.call_count += 1
        return {
            "seasonal_summary": "Above-normal rainfall expected over next 30 days; warm nights.",
            "next_7d_precip_mm": self.next_7d_precip_mm,
            "accumulated_gdd": self.accumulated_gdd if planting_date else None,
        }


class MockMarketTool:
    """Reference regional market/input price adapter."""

    def __init__(self) -> None:
        self.call_count = 0

    def get_regional_prices(self, region_id: str) -> dict[str, Any]:
        self.call_count += 1
        return {
            "urea_status": "elevated_price",
            "compost_local_supply": "available",
            "region_id": region_id,
        }


class RuleBasedMockLLM:
    """Deterministic local LLM stub so the package & tests run with zero API keys.

    In production, replace with a 20-line wrapper calling Gemini / OpenAI / Anthropic
    with Structured Outputs (response_schema=TurnExtraction) for Pass 1.
    """

    def extract_turn(self, system_prompt: str, user_message: str) -> TurnExtraction:
        msg = user_message.lower()
        decision_type = "general_agronomy"
        if any(k in msg for k in ("nitrogen", "fertiliz", "urea", "side-dress", "nutrient", "compost")):
            decision_type = "nutrient_management"
        elif any(k in msg for k in ("irrigat", "water", "drip", "drought")):
            decision_type = "irrigation_scheduling"
        elif any(k in msg for k in ("plant", "sow", "seed", "variety", "cultivar")):
            decision_type = "planting_decision"
        elif any(k in msg for k in ("pest", "weed", "fung", "spray", "insect")):
            decision_type = "pest_management"
        elif any(k in msg for k in ("buy", "invest", "sensor", "equipment", "terrace", "agroforestry")):
            decision_type = "technology_adoption"

        extracted: dict[str, Any] = {}
        if "organic" in msg:
            extracted["production_regime"] = "organic"
        elif "conventional" in msg:
            extracted["production_regime"] = "conventional"
        if "corn" in msg or "maize" in msg:
            extracted["crop_species"] = "maize"
        elif "rice" in msg:
            extracted["crop_species"] = "rice"
        if "lease" in msg or "rent" in msg:
            extracted["land_tenure"] = "annual_lease"
        elif "own the land" in msg or "owned" in msg:
            extracted["land_tenure"] = "owned"
        if "landlord" in msg:
            extracted["decision_authority"] = "landlord_required"
        if "manual" in msg or "hand" in msg:
            extracted["equipment_access"] = "manual_only"
        elif "broadcast" in msg:
            extracted["equipment_access"] = "broadcast_only"
        elif "split-application" in msg or "side-dress rig" in msg:
            extracted["equipment_access"] = "owned_full"
        if "no cash" in msg or "zero cash" in msg or "cannot afford" in msg:
            extracted["cash_and_credit_access"] = "zero_cash_only"
        if "drudgery" in msg or "no extra weeding" in msg or "limited labor" in msg:
            extracted["labor_and_time_budget"] = "high_drudgery_sensitive"
        if "groundwater" in msg or "leach" in msg:
            extracted["stewardship_priority"] = "groundwater_protection"
        if "v6" in msg or "knee-high" in msg:
            extracted["crop_growth_stage"] = "V6_vegetative"

        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", msg)
        if date_match:
            extracted["planting_date"] = date_match.group(1)

        return TurnExtraction(
            decision_type=decision_type,
            decision_horizon="operational" if "this week" in msg or "today" in msg else "tactical",
            extracted_fields=extracted,
        )

    def generate_advisory(self, system_prompt: str, user_payload: str) -> str:
        payload = json.loads(user_payload)
        mode = payload["mode"]
        directives = payload["boundary_directives"]
        missing = payload["missing_slots"]
        known = payload["gate_context"]["known"]

        lines = [f"[MODE: {mode}]"]
        soil = known.get("soil_texture", {}).get("value", "unknown")
        rain = known.get("short_term_rain_mm", {}).get("value", "unknown")
        lines.append(f"Hydrated Ground & Temporal Context: soil={soil}, 7d_rain_mm={rain}.")

        if directives:
            lines.append("Enforced Cross-Domain Boundaries:")
            for d in directives:
                lines.append(f"- ({d['pair']}) {d['directive']}")

        if mode == "stratify_and_elicit":
            lines.append("Stratified Pathways (avoiding generic defaults):")
            lines.append("- Option A (Low-cash / low-labor pathway): Use split micro-dosing or locally available organic amendment timed after heavy rain.")
            lines.append("- Option B (Mechanized / capital-available pathway): Use precision split application or stabilized release source once field is trafficable.")
            if payload.get("elicitation_questions"):
                lines.append("Quick follow-up (max 2):")
                for q in payload["elicitation_questions"]:
                    lines.append(f"- {q}")
        else:
            regime = known.get("production_regime", {}).get("value", "standard")
            equip = known.get("equipment_access", {}).get("value", "available")
            lines.append(
                f"Tailored Recommendation for regime={regime}, equipment={equip}: "
                "Align timing after the forecast rain window and match application method to your operational capacity."
            )

        return "\n".join(lines)
