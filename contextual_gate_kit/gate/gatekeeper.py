"""Decision-type requirement matrix, sensitivity ranking, and 2-question ceiling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gate.schema import DecisionType, GATEState

# Ordered by decision sensitivity (highest-impact missing slots asked first)
GOVERNING_SLOTS: dict[DecisionType, list[str]] = {
    "nutrient_management": [
        "soil_texture",
        "short_term_rain_mm",
        "crop_growth_stage",
        "production_regime",
        "equipment_access",
        "cash_and_credit_access",
        "stewardship_priority",
    ],
    "irrigation_scheduling": [
        "available_water_cap",
        "seasonal_outlook",
        "crop_growth_stage",
        "irrigation_infra",
        "labor_and_time_budget",
        "risk_posture",
    ],
    "planting_decision": [
        "soil_texture",
        "seasonal_outlook",
        "land_tenure",
        "cash_and_credit_access",
        "decision_authority",
        "risk_posture",
    ],
    "pest_management": [
        "crop_growth_stage",
        "short_term_rain_mm",
        "production_regime",
        "labor_and_time_budget",
        "input_market_access",
        "stewardship_priority",
    ],
    "technology_adoption": [
        "land_tenure",
        "decision_authority",
        "cash_and_credit_access",
        "labor_and_time_budget",
        "risk_posture",
    ],
    "general_agronomy": [
        "soil_texture",
        "seasonal_outlook",
        "production_regime",
        "equipment_access",
        "risk_posture",
    ],
    # ADDED (web search): prices and schemes depend on the crop; the place is always known
    # (the field's saved location), so the crop is the only required slot
    "market_and_policy": [
        "crop_species",
    ],
}

# Practice-anchored, non-intrusive questions (never ask abstract demographic questions)
ELICITATION_TEMPLATES: dict[str, str] = {
    # ADDED (web search): needed by market_and_policy
    "crop_species": "Which crop is this about (for example maize, beans, wheat or soybean)?",
    "crop_growth_stage": "Roughly what growth stage is the crop at right now (or what date did you plant)?",
    "production_regime": "Are you managing this field conventionally, organically, or under conservation/no-till practices?",
    "equipment_access": "What equipment can you use for this field (owned machinery, custom hire/coop, broadcast-only, or manual)?",
    "cash_and_credit_access": "Do you have budget or credit available for purchased inputs right now, or do you need a low/zero-cash option?",
    "labor_and_time_budget": "Is household or hired labor tight right now, or should we avoid labor-heavy manual steps?",
    "land_tenure": "Is this plot owned, under a multi-year lease, or on an annual/sharecrop arrangement?",
    "decision_authority": "Can you make this management change directly, or does it need landlord or joint household sign-off?",
    "input_market_access": "Can you easily obtain specialty inputs locally, or do you rely on a cooperative or on-farm materials?",
    "irrigation_infra": "Is this field rainfed, or do you have access to drip, sprinkler, or furrow irrigation?",
    "stewardship_priority": "Beyond yield, are you prioritizing specific goals like groundwater protection or long-term soil health?",
    "risk_posture": "For this decision, are you aiming to protect against downside loss or push for maximum yield?",
}


@dataclass(frozen=True)
class GateDecision:
    mode: Literal["tailored_recommend", "stratify_and_elicit"]
    missing_slots: list[str]
    elicitation_questions: list[str]


def evaluate_gate(
    decision_type: DecisionType,
    state: GATEState,
    max_questions: int = 2,
) -> GateDecision:
    """Enforce hard mode lock: block single-path advice whenever governing slots are unknown."""
    required = GOVERNING_SLOTS.get(decision_type, GOVERNING_SLOTS["general_agronomy"])
    missing = [slot_name for slot_name in required if not getattr(state, slot_name).is_fresh()]

    if not missing:
        return GateDecision(
            mode="tailored_recommend",
            missing_slots=[],
            elicitation_questions=[],
        )

    # Cap follow-up questions to avoid response fatigue
    top_missing = missing[:max_questions]
    questions = [
        ELICITATION_TEMPLATES[s] for s in top_missing if s in ELICITATION_TEMPLATES
    ]
    return GateDecision(
        mode="stratify_and_elicit",
        missing_slots=missing,
        elicitation_questions=questions,
    )
