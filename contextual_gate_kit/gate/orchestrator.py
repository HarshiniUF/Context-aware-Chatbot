"""Single-entry orchestrator enforcing Contextual GATE around existing tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from gate.adapters import (
    LLMClientAdapter,
    MarketToolAdapter,
    PlaceCheckAdapter,
    SoilToolAdapter,
    WeatherToolAdapter,
    WebSearchToolAdapter,
)
from gate.boundaries import run_boundary_checks
from gate.gatekeeper import GateDecision, evaluate_gate
from gate.hydrator import find_earlier_web_results, hydrate_turn  # noqa: F401 (re-exported)
from gate.prompts import STRATIFY_SYNTHESIS_PROMPT, TAILORED_SYNTHESIS_PROMPT
from gate.schema import BoundaryDirective, DecisionType, GATEState, utc_now
from gate.store import FarmProfileStore


@dataclass
class TurnResult:
    """Structured return object for your chat UI, API response, and audit logging."""

    reply: str
    decision_type: DecisionType
    gate_decision: GateDecision
    boundary_directives: list[BoundaryDirective]
    gate_state: GATEState
    # ADDED: web results reused from an earlier turn on the same topic (None if not used)
    earlier_web_results: dict[str, Any] | None = None
    # ADDED: set when the farmer named a different place than this field; no advice given
    place_mismatch: dict[str, Any] | None = None


def _web_result_view(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r.get(k) for k in ("title", "source", "url", "published", "content")} for r in results]


def place_mismatch_reply(check: dict[str, Any], location_name: str | None) -> str:
    """Fixed reply (no LLM call) when the farmer named another place than this field."""
    named = check.get("resolved_name") or check.get("mentioned")
    saved = location_name or f"{check.get('field_lat', 0):.2f}, {check.get('field_lon', 0):.2f}"
    distance = check.get("distance_km")
    far = f", about {distance:,} km away" if isinstance(distance, (int, float)) and distance >= 1 else ""
    return (
        f"You mentioned your farm is in {named}, but this field is saved at {saved}{far}. "
        "The weather and soil information I have is for the saved field, so I have not "
        f"answered yet: advice based on it would be wrong for {named}. Please open a field "
        "for that place, or tell me this question is about the saved field."
    )


class GateOrchestrator:
    """Drop-in middleware enforcing Contextual GATE on every agricultural chat turn."""

    def __init__(
        self,
        *,
        store: FarmProfileStore,
        soil_tool: SoilToolAdapter,
        weather_tool: WeatherToolAdapter,
        llm_client: LLMClientAdapter,
        market_tool: MarketToolAdapter | None = None,
        max_elicitation_questions: int = 2,
        # CHANGED: 10 turns (was 3), the same as tool_agent.py's MAX_HISTORY_TURNS
        history_turns: int = 10,
        web_tool: WebSearchToolAdapter | None = None,  # ADDED (web search); None = off
        place_checker: PlaceCheckAdapter | None = None,  # ADDED (place check); None = off
    ) -> None:
        self.store = store
        self.soil_tool = soil_tool
        self.weather_tool = weather_tool
        self.market_tool = market_tool
        self.llm_client = llm_client
        self.max_elicitation_questions = max_elicitation_questions
        self.history_turns = history_turns
        self.web_tool = web_tool
        self.place_checker = place_checker

    def handle_turn(
        self,
        *,
        farmer_id: str,
        field_id: str,
        region_id: str,
        lat: float,
        lon: float,
        user_message: str,
        location_name: str | None = None,  # ADDED (web search): e.g. "Kitale, Kenya"
        check_place: bool = True,  # ADDED (place check): False = farmer confirmed this field
    ) -> TurnResult:
        # ADDED (bug 2 fix): recent turns for this farmer x field (isolated like the profiles)
        conversation = self.store.recent_turns(farmer_id, field_id, limit=self.history_turns)

        # 1. Deterministic Pre-Flight Hydration (3-tier DB + Pass-1 Extraction + Soil/Weather Tools)
        decision_type, state, region, farmer, field = hydrate_turn(
            farmer_id=farmer_id,
            field_id=field_id,
            region_id=region_id,
            lat=lat,
            lon=lon,
            user_message=user_message,
            store=self.store,
            soil_tool=self.soil_tool,
            weather_tool=self.weather_tool,
            llm_client=self.llm_client,
            market_tool=self.market_tool,
            conversation=conversation,
            web_tool=self.web_tool,
            location_name=location_name,
            place_checker=self.place_checker,
            check_place=check_place,
        )

        # ADDED (place check): another place than this field -> no advice, nothing saved,
        # and the turn is not added to this field's conversation
        if state.place_check and state.place_check.get("status") == "different":
            return TurnResult(
                reply=place_mismatch_reply(state.place_check, state.location_name),
                decision_type=decision_type,
                gate_decision=evaluate_gate(decision_type=decision_type, state=state,
                                            max_questions=self.max_elicitation_questions),
                boundary_directives=[],
                gate_state=state,
                place_mismatch=state.place_check,
            )

        # 2. Hard Gatekeeper (locks mode + caps questions to avoid fatigue)
        gate_decision = evaluate_gate(
            decision_type=decision_type,
            state=state,
            max_questions=self.max_elicitation_questions,
        )

        # 3. Deterministic Cross-Domain Boundary Filter (G×T, E×A, G×A, E×T)
        directives = run_boundary_checks(state)

        # 4. Pass 2 Synthesis conditioned on locked mode & verified directives
        system_prompt = (
            TAILORED_SYNTHESIS_PROMPT
            if gate_decision.mode == "tailored_recommend"
            else STRATIFY_SYNTHESIS_PROMPT
        )
        payload = {
            "user_message": user_message,
            "decision_type": decision_type,
            "mode": gate_decision.mode,
            "missing_slots": gate_decision.missing_slots,
            "elicitation_questions": gate_decision.elicitation_questions,
            "boundary_directives": [d.model_dump() for d in directives],
            "gate_context": state.to_compact_context(),
            # ADDED (bug 2 fix): so a follow-up answer is understood in context
            "recent_conversation": [
                {"farmer": t["user_message"], "assistant": t["reply"]} for t in conversation
            ],
        }
        # ADDED (web search): only when a search ran this turn
        if state.web_search is not None:
            payload["web_results"] = {
                "searched": True,
                "ok": state.web_search.get("ok", False),
                "queries": state.web_search.get("queries", []),
                "recency_days": state.web_search.get("recency_days"),
                "results": _web_result_view(state.web_search.get("results", [])),
                "error": state.web_search.get("error"),
            }
        # ADDED (web search follow-ups): results found for the earlier question on this topic
        earlier = find_earlier_web_results(conversation, decision_type, state.web_search, utc_now())
        if earlier is not None:
            payload["earlier_web_results"] = {
                "for_question": earlier["for_question"],
                "searched_at": earlier["searched_at"],
                "queries": earlier.get("queries", []),
                "results": _web_result_view(earlier["results"]),
            }
        reply = self.llm_client.generate_advisory(
            system_prompt=system_prompt,
            user_payload=json.dumps(payload, default=str),
        )

        # 5. Closed-loop Sync: write updated facts back to Regional / Farmer / Field tiers
        self.store.sync_from_gate_state(state, region, farmer, field)
        self.store.append_turn(
            farmer_id=farmer_id,
            field_id=field_id,
            decision_type=decision_type,
            mode=gate_decision.mode,
            user_message=user_message,
            reply=reply,
            # ADDED: this turn's search, or the earlier one it reused, so the next follow-up
            # can use it too (age is still measured from the original search time)
            web_search=state.web_search if (state.web_search or {}).get("results") else earlier,
        )

        return TurnResult(
            reply=reply,
            decision_type=decision_type,
            gate_decision=gate_decision,
            boundary_directives=directives,
            gate_state=state,
            earlier_web_results=earlier,
        )
