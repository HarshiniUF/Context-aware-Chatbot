"""Typed Contextual GATE state models with provenance, TTL, and 3-tier scoping."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal[
    "soil_tool",
    "weather_tool",
    "market_tool",
    "derived_gdd",
    "regional_db",
    "farmer_db",
    "field_db",
    "user_chat",
    "unknown",
]

DecisionType = Literal[
    "nutrient_management",
    "irrigation_scheduling",
    "planting_decision",
    "pest_management",
    "technology_adoption",
    "general_agronomy",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Slot(BaseModel):
    """Single contextual variable with source provenance and expiration TTL."""

    value: Any = None
    source: SourceType = "unknown"
    updated_at: datetime | None = None
    ttl_days: int = 365

    def is_fresh(self, now: datetime | None = None) -> bool:
        if self.value is None or self.source == "unknown":
            return False
        if self.updated_at is None:
            return True
        ref = now or utc_now()
        updated = (
            self.updated_at
            if self.updated_at.tzinfo is not None
            else self.updated_at.replace(tzinfo=timezone.utc)
        )
        return (ref - updated) <= timedelta(days=self.ttl_days)

    @classmethod
    def populated(
        cls,
        value: Any,
        source: SourceType,
        ttl_days: int,
        updated_at: datetime | None = None,
    ) -> "Slot":
        return cls(
            value=value,
            source=source,
            updated_at=updated_at or utc_now(),
            ttl_days=ttl_days,
        )


# ---------------------------------------------------------------------------
# 3-Tier Persistent Storage Models (Region -> Farmer -> Field)
# ---------------------------------------------------------------------------


class RegionalProfile(BaseModel):
    """Shared district/grid-level context (market prices, local input availability)."""

    region_id: str
    local_input_prices: Slot = Field(default_factory=lambda: Slot(ttl_days=14))
    regional_market_demand: Slot = Field(default_factory=lambda: Slot(ttl_days=14))


class FarmerProfile(BaseModel):
    """Household/farmer-scoped A (Action Feasibility) and E (End Values).

    Action Feasibility is modeled via functional capabilities and decision rights
    rather than demographic labels, avoiding stereotyping while capturing how
    social, gender, and institutional norms shape execution feasibility.
    """

    farmer_id: str

    # Action Feasibility (household level)
    decision_authority: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "autonomous" | "joint_household" | "landlord_required" | "cooperative"
    cash_and_credit_access: Slot = Field(default_factory=lambda: Slot(ttl_days=90))
    # e.g., "liquid" | "seasonal_credit" | "constrained" | "zero_cash_only"
    input_market_access: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    # e.g., "direct_local" | "restricted_mobility" | "via_coop_or_dealer"
    labor_and_time_budget: Slot = Field(default_factory=lambda: Slot(ttl_days=30))
    # e.g., "flexible" | "peak_constrained" | "high_drudgery_sensitive"
    equipment_access: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    # e.g., "owned_full" | "custom_hire" | "coop_shared" | "broadcast_only" | "manual_only"

    # End Values (household level)
    stewardship_priority: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "groundwater_protection" | "soil_health" | "biodiversity" | "balanced"
    risk_posture: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "downside_protection" | "balanced" | "max_yield"


class FieldProfile(BaseModel):
    """Plot-scoped G (Ground Conditions), parcel-specific A, and cached T."""

    field_id: str
    farmer_id: str
    region_id: str
    lat: float
    lon: float

    # Ground Conditions (static/slow-changing -> long TTL)
    soil_texture: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    available_water_cap: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    soil_organic_matter: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    production_regime: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "conventional" | "organic" | "regenerative" | "conservation_tillage"
    rotation_legacy: Slot = Field(default_factory=lambda: Slot(ttl_days=365))

    # Ground Conditions (seasonal / derived)
    crop_species: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    planting_date: Slot = Field(default_factory=lambda: Slot(ttl_days=180))  # ISO YYYY-MM-DD
    crop_growth_stage: Slot = Field(default_factory=lambda: Slot(ttl_days=10))

    # Parcel-specific Action Feasibility (a farmer can own Plot A and lease Plot B)
    land_tenure: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "owned" | "multi_year_lease" | "annual_lease" | "sharecrop"
    irrigation_infra: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    # e.g., "rainfed" | "drip" | "sprinkler" | "furrow"

    # Temporal Fit (volatile -> short TTL, refreshed by seasonal weather tool)
    seasonal_outlook: Slot = Field(default_factory=lambda: Slot(ttl_days=7))
    short_term_rain_mm: Slot = Field(default_factory=lambda: Slot(ttl_days=1))
    accumulated_gdd: Slot = Field(default_factory=lambda: Slot(ttl_days=1))


# ---------------------------------------------------------------------------
# Merged Turn-Scoped GATE State & Extraction Contract
# ---------------------------------------------------------------------------


class GATEState(BaseModel):
    """Unified, turn-scoped GATE context merged from Region, Farmer, Field, and Live Chat."""

    farmer_id: str
    field_id: str
    region_id: str

    # G: Ground Conditions
    soil_texture: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    available_water_cap: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    soil_organic_matter: Slot = Field(default_factory=lambda: Slot(ttl_days=1825))
    production_regime: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    rotation_legacy: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    crop_species: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    planting_date: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    crop_growth_stage: Slot = Field(default_factory=lambda: Slot(ttl_days=10))

    # A: Action Feasibility
    decision_authority: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    cash_and_credit_access: Slot = Field(default_factory=lambda: Slot(ttl_days=90))
    input_market_access: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    labor_and_time_budget: Slot = Field(default_factory=lambda: Slot(ttl_days=30))
    equipment_access: Slot = Field(default_factory=lambda: Slot(ttl_days=180))
    land_tenure: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    irrigation_infra: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    local_input_prices: Slot = Field(default_factory=lambda: Slot(ttl_days=14))

    # T: Temporal Fit
    seasonal_outlook: Slot = Field(default_factory=lambda: Slot(ttl_days=7))
    short_term_rain_mm: Slot = Field(default_factory=lambda: Slot(ttl_days=1))
    accumulated_gdd: Slot = Field(default_factory=lambda: Slot(ttl_days=1))
    decision_horizon: Slot = Field(default_factory=lambda: Slot(ttl_days=7))

    # E: End Values
    stewardship_priority: Slot = Field(default_factory=lambda: Slot(ttl_days=365))
    risk_posture: Slot = Field(default_factory=lambda: Slot(ttl_days=365))

    def to_compact_context(self) -> dict[str, Any]:
        """Serialize known fresh values and explicitly list unknowns for the LLM."""
        known: dict[str, Any] = {}
        unknown: list[str] = []
        for name in self.__class__.model_fields:
            val = getattr(self, name)
            if isinstance(val, Slot):
                if val.is_fresh():
                    known[name] = {"value": val.value, "source": val.source}
                else:
                    unknown.append(name)
        return {
            "scope": {
                "farmer_id": self.farmer_id,
                "field_id": self.field_id,
                "region_id": self.region_id,
            },
            "known": known,
            "unknown": unknown,
        }


class TurnExtraction(BaseModel):
    """Structured Pass-1 output from the LLM classifying intent and extracting new facts."""

    decision_type: DecisionType = "general_agronomy"
    decision_horizon: Literal["operational", "tactical", "strategic"] | None = None
    extracted_fields: dict[str, Any] = Field(default_factory=dict)


class BoundaryDirective(BaseModel):
    """Deterministic or critic-generated cross-domain constraint."""

    pair: Literal["G×A", "E×A", "G×T", "E×T"]
    rule_id: str
    severity: Literal["block", "warn"]
    directive: str
