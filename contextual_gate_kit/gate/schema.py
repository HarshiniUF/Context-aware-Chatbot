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
    # ADDED (web search): crop and input prices, MSP, selling, government schemes/subsidies.
    # Answered from web search now; the future market-price tool plugs in here too.
    "market_and_policy",
]

# ADDED (web search): limits for the queries the extraction LLM may ask for
MAX_SEARCH_QUERIES = 4
MAX_QUERY_CHARS = 200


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
    # ADDED (web search): place name of the field (e.g. "Kitale, Kenya"); web queries use
    # the saved place, never a place guessed from the message
    location_name: str | None = None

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
    # ADDED: observed rain over the last 30 days vs the 1991-2020 normal (historical tool)
    recent_rain_vs_normal: Slot = Field(default_factory=lambda: Slot(ttl_days=1))


# ---------------------------------------------------------------------------
# Merged Turn-Scoped GATE State & Extraction Contract
# ---------------------------------------------------------------------------


class GATEState(BaseModel):
    """Unified, turn-scoped GATE context merged from Region, Farmer, Field, and Live Chat."""

    farmer_id: str
    field_id: str
    region_id: str
    # ADDED (web search): turn-scoped, not slots and never saved to the database
    location_name: str | None = None
    web_search: dict[str, Any] | None = None  # normalized WebSearchAdapter output
    # ADDED (place check): result of comparing the place the farmer named with the field
    place_check: dict[str, Any] | None = None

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
    recent_rain_vs_normal: Slot = Field(default_factory=lambda: Slot(ttl_days=1))  # ADDED (observed past)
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
                "location_name": self.location_name,  # ADDED
            },
            "known": known,
            "unknown": unknown,
        }


class TurnExtraction(BaseModel):
    """Structured Pass-1 output from the LLM classifying intent and extracting new facts."""

    decision_type: DecisionType = "general_agronomy"
    decision_horizon: Literal["operational", "tactical", "strategic"] | None = None
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    # ADDED (web search): whether the answer needs current information from the internet
    needs_web_search: bool = False
    search_queries: list[str] = Field(default_factory=list)
    search_recency_days: int | None = None
    # ADDED (place check): where the farmer says THIS farm is, if named in the message
    farm_location_mentioned: str | None = None


class BoundaryDirective(BaseModel):
    """Deterministic or critic-generated cross-domain constraint."""

    pair: Literal["G×A", "E×A", "G×T", "E×T"]
    rule_id: str
    severity: Literal["block", "warn"]
    directive: str


# ---------------------------------------------------------------------------
# ADDED (bug 4 fix): fixed vocabularies for facts extracted from chat
# ---------------------------------------------------------------------------
# The boundary rules compare exact strings ("organic", "zero_cash_only", ...). Free-text
# values like "Organic farming" or "no money" would silently skip those rules, so the
# extraction schema only allows these values, and the hydrator drops anything else.


class ExtractedFacts(BaseModel):
    """Facts the farmer explicitly stated in this message; null when not stated."""

    production_regime: Literal["conventional", "organic", "regenerative", "conservation_tillage"] | None = None
    rotation_legacy: str | None = Field(default=None, description="Previous crop(s) on this field, plain words.")
    crop_species: str | None = Field(
        default=None, description="Crop in lowercase English, e.g. 'maize' (also for 'corn'), 'rice', 'cassava'."
    )
    planting_date: str | None = Field(
        default=None,
        description="YYYY-MM-DD. Convert relative dates ('3 weeks ago') using today's date given in the message.",
    )
    crop_growth_stage: str | None = Field(
        default=None, description="Stage as stated, e.g. 'V6', 'knee-high', 'tasseling', 'flowering'."
    )
    decision_authority: Literal["autonomous", "joint_household", "landlord_required", "cooperative"] | None = None
    cash_and_credit_access: Literal["liquid", "seasonal_credit", "constrained", "zero_cash_only"] | None = None
    input_market_access: Literal["direct_local", "restricted_mobility", "via_coop_or_dealer"] | None = None
    labor_and_time_budget: Literal["flexible", "peak_constrained", "high_drudgery_sensitive"] | None = None
    equipment_access: Literal["owned_full", "custom_hire", "coop_shared", "broadcast_only", "manual_only"] | None = None
    land_tenure: Literal["owned", "multi_year_lease", "annual_lease", "sharecrop"] | None = None
    irrigation_infra: Literal["rainfed", "drip", "sprinkler", "furrow"] | None = None
    stewardship_priority: Literal["groundwater_protection", "soil_health", "biodiversity", "balanced"] | None = None
    risk_posture: Literal["downside_protection", "balanced", "max_yield"] | None = None


class StrictTurnExtraction(BaseModel):
    """Structured-output schema sent to the LLM for Pass 1 (converted to TurnExtraction)."""

    decision_type: DecisionType = Field(
        description="The decision the farmer is asking about. If the message only answers the "
        "assistant's follow-up questions, keep the previous decision type."
    )
    decision_horizon: Literal["operational", "tactical", "strategic"] | None = Field(
        default=None, description="operational = this week; tactical = this season; strategic = multi-year."
    )
    facts: ExtractedFacts = Field(default_factory=ExtractedFacts)
    # ADDED (web search)
    needs_web_search: bool = Field(
        default=False,
        description="True when a good answer needs current or local information that the "
        "soil and weather tools do not have: prices of crops or inputs, MSP, markets, "
        "government schemes or subsidies, pest/disease outbreaks, recommended varieties, "
        "local fertilizer or planting guidance, recent news. False for weather and soil.",
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="1-3 specific web search queries (at most 4) when needs_web_search is "
        "true: crop + topic + the field's saved location, and month and year for prices "
        "and news. Never include the farmer's name or other personal details.",
    )
    search_recency_days: int | None = Field(
        default=None,
        description="Only pages from the last N days: ~30 for prices and outbreaks, "
        "~365 for schemes and varieties, null for general guidance.",
    )
    # ADDED (place check)
    farm_location_mentioned: str | None = Field(
        default=None,
        description="Where the farmer says THEIR OWN farm or field is, if the CURRENT message "
        "names it, written as 'Town or district, State, Country' with spelling corrected; for "
        "a vague area use the region and country (e.g. 'eastern UP' -> 'Uttar Pradesh, "
        "India'). Null if no place is given for their own farm, or the place is only a "
        "market, a town they sell in, or someone else's farm.",
    )

    def to_turn_extraction(self) -> TurnExtraction:
        return TurnExtraction(
            decision_type=self.decision_type,
            decision_horizon=self.decision_horizon,
            extracted_fields=self.facts.model_dump(exclude_none=True),
            needs_web_search=self.needs_web_search,
            search_queries=self.search_queries,
            search_recency_days=self.search_recency_days,
            farm_location_mentioned=self.farm_location_mentioned,
        )


def _literal_values(annotation: Any) -> tuple[str, ...] | None:
    """('organic', ...) from Literal[...] | None; None for free-text fields."""
    from typing import get_args, get_origin

    for arg in get_args(annotation) or (annotation,):
        if get_origin(arg) is Literal:
            return get_args(arg)
    return None


# Slot names the chat is allowed to set, and the allowed values for the enumerated ones
EXTRACTABLE_SLOTS: frozenset[str] = frozenset(ExtractedFacts.model_fields)
ALLOWED_VALUES: dict[str, tuple[str, ...]] = {
    name: values
    for name, field in ExtractedFacts.model_fields.items()
    if (values := _literal_values(field.annotation)) is not None
}
