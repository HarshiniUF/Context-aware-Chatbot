"""Deterministic cross-domain boundary checks (G×A, E×A, G×T, E×T)."""

from __future__ import annotations

from gate.schema import BoundaryDirective, GATEState


def run_boundary_checks(state: GATEState) -> list[BoundaryDirective]:
    """Evaluate hard cross-domain interactions before advice synthesis."""
    directives: list[BoundaryDirective] = []

    soil = str(state.soil_texture.value or "").lower() if state.soil_texture.is_fresh() else ""
    rain = (
        float(state.short_term_rain_mm.value)
        if state.short_term_rain_mm.is_fresh() and state.short_term_rain_mm.value is not None
        else None
    )
    regime = (
        str(state.production_regime.value or "").lower()
        if state.production_regime.is_fresh()
        else ""
    )
    tenure = str(state.land_tenure.value or "").lower() if state.land_tenure.is_fresh() else ""
    authority = (
        str(state.decision_authority.value or "").lower()
        if state.decision_authority.is_fresh()
        else ""
    )
    labor = (
        str(state.labor_and_time_budget.value or "").lower()
        if state.labor_and_time_budget.is_fresh()
        else ""
    )
    cash = (
        str(state.cash_and_credit_access.value or "").lower()
        if state.cash_and_credit_access.is_fresh()
        else ""
    )
    market_access = (
        str(state.input_market_access.value or "").lower()
        if state.input_market_access.is_fresh()
        else ""
    )
    equipment = (
        str(state.equipment_access.value or "").lower()
        if state.equipment_access.is_fresh()
        else ""
    )
    stewardship = (
        str(state.stewardship_priority.value or "").lower()
        if state.stewardship_priority.is_fresh()
        else ""
    )

    # ------------------------------------------------------------------
    # 1. G × T (Responsiveness: soil + weather + phenology alignment)
    # ------------------------------------------------------------------
    if soil in ("sand", "loamy_sand", "sandy_loam") and rain is not None and rain >= 30.0:
        directives.append(
            BoundaryDirective(
                pair="G×T",
                rule_id="leaching_washout_block",
                severity="block",
                directive=(
                    f"Soil is coarse ({soil}) and 7-day forecast rain is {rain:.0f} mm. "
                    "Do NOT recommend a single heavy soluble nitrogen dose or pre-rain foliar spray; "
                    "recommend split timing or waiting until after the heavy rain window."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 2. E × A (Normative Boundary: ethics, organic, stewardship rules)
    # ------------------------------------------------------------------
    if regime == "organic":
        directives.append(
            BoundaryDirective(
                pair="E×A",
                rule_id="organic_input_only",
                severity="block",
                directive=(
                    "Field is under organic management. Exclude all synthetic fertilizers, "
                    "synthetic herbicides, and synthetic pesticides."
                ),
            )
        )

    if stewardship == "groundwater_protection":
        directives.append(
            BoundaryDirective(
                pair="E×A",
                rule_id="groundwater_stewardship_limit",
                severity="warn",
                directive=(
                    "Farmer prioritizes groundwater protection. Prefer slow-release, split-dose, "
                    "or organic nutrient sources and explicitly note nitrate leaching trade-offs."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 3. G × A (Demand–Supply Alignment: labor, cash, equipment, mobility)
    # ------------------------------------------------------------------
    if labor == "high_drudgery_sensitive":
        directives.append(
            BoundaryDirective(
                pair="G×A",
                rule_id="prevent_labor_drudgery_shift",
                severity="block",
                directive=(
                    "Household labor is drudgery-sensitive. Do NOT recommend labor-intensive "
                    "manual weeding, frequent hand-watering, or multi-pass manual interventions "
                    "without providing a low-labor alternative."
                ),
            )
        )

    if cash == "zero_cash_only":
        directives.append(
            BoundaryDirective(
                pair="G×A",
                rule_id="zero_cash_constraint",
                severity="block",
                directive=(
                    "Farmer currently has zero cash/credit for purchased inputs. Restrict primary "
                    "options to on-farm resources, timing adjustments, residue management, or "
                    "zero-cash agronomic practices."
                ),
            )
        )

    if market_access == "restricted_mobility":
        directives.append(
            BoundaryDirective(
                pair="G×A",
                rule_id="restricted_market_access",
                severity="warn",
                directive=(
                    "Farmer has restricted mobility to distant agro-dealers. Prioritize locally "
                    "sourced, on-farm, or cooperative-delivered inputs over specialty products."
                ),
            )
        )

    if equipment in ("manual_only", "broadcast_only"):
        directives.append(
            BoundaryDirective(
                pair="G×A",
                rule_id="equipment_ceiling",
                severity="block",
                directive=(
                    f"Equipment access is '{equipment}'. Do NOT assume variable-rate, "
                    "knifed-in, or mechanized side-dress machinery unless explicitly framed as "
                    "an optional custom-hire upgrade."
                ),
            )
        )

    # ------------------------------------------------------------------
    # 4. E × T (Purposefulness: tenure & authority vs. decision horizon)
    # ------------------------------------------------------------------
    if tenure in ("annual_lease", "sharecrop") or authority == "landlord_required":
        directives.append(
            BoundaryDirective(
                pair="E×T",
                rule_id="tenure_horizon_alignment",
                severity="warn",
                directive=(
                    "Parcel is on a short-term/sharecrop lease or requires landlord approval. "
                    "Prioritize single-season payback practices; flag landlord sign-off before "
                    "proposing multi-year capital or soil-infrastructure investments."
                ),
            )
        )

    return directives
